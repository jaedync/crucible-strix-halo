// Live gfx1151 GPU parity test for GLM-5.3-Flash (glm5_next) Wave32 kernels + tiny end-to-end forward pass
// (mHC, KDA decode + prefill, NoPE MLA absorbed + decompressed, FP8 E4M3FN latent KV, DSA indexer,
//  sigmoid noaux_tc MoE + ungated shared expert, MTP layer-45 fusion, and glm5_next_vision tower).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../../engine/model/glm5next/cpu_ref.h"
#include "../../engine/model/glm5next/gpu_exl3_kernels.h"
#include "../../engine/model/glm5next/gpu_kda_kernels.h"
#include "../../engine/model/glm5next/gpu_mhc_kernels.h"
#include "../../engine/model/glm5next/gpu_mla_dsa_kernels.h"
#include "../../engine/model/glm5next/gpu_model.h"
#include "../../engine/model/glm5next/gpu_moe_kernels.h"
#include "../../engine/model/glm5next/gpu_vision_kernels.h"
#include "../../engine/model/glm5next/vision_ref.h"
#include "dsa_long_cases.h"
#include "dsa_oracle.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace crucible::glm5next;

#define HIP_CHECK(expr)                                                                         \
  do {                                                                                          \
    hipError_t _err = (expr);                                                                   \
    if (_err != hipSuccess) {                                                                   \
      std::cerr << "HIP ERROR " << hipGetErrorString(_err) << " at " << __LINE__ << "\n";       \
      std::exit(1);                                                                             \
    }                                                                                           \
  } while (0)

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  size_t count = 0;

  explicit DevBuf(size_t n) : count(n) {
    if (n > 0) HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
  }
  explicit DevBuf(const std::vector<T>& host) : DevBuf(host.size()) {
    if (!host.empty()) HIP_CHECK(hipMemcpy(ptr, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  ~DevBuf() {
    if (ptr) (void)hipFree(ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  std::vector<T> ToHost() const {
    std::vector<T> out(count);
    if (count > 0) HIP_CHECK(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
    return out;
  }
};

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    std::cerr << "FAIL: size mismatch " << a.size() << " vs " << b.size() << "\n";
    std::exit(1);
  }
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      std::cerr << "FAIL: non-finite value at index " << i << "\n";
      std::exit(1);
    }
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

void CheckParity(const char* name, float err, float tol) {
  std::printf("  %-36s max_abs_err = %.3e (tol %.1e) [%s]\n", name, err, tol, (err <= tol) ? "PASS" : "FAIL");
  if (!(err <= tol)) std::exit(1);
}

std::vector<float> RandVec(std::mt19937& rng, size_t n, float lo = -0.5f, float hi = 0.5f) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (float& v : out) v = dist(rng);
  return out;
}

template <typename T>
void CheckPrefillBits(const char* name, const DevBuf<T>& ref, const DevBuf<T>& got) {
  HIP_CHECK(hipGetLastError());
  const auto a = ref.ToHost();
  const auto b = got.ToHost();
  CheckParity(name, (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T))) ? 1.f : 0.f, 0.f);
}

// Pre-change single-buffered staging reference for the F16-stream mHC dynamic-coefficient kernel.
__global__ void __launch_bounds__(256) ReferenceMhcDynamicStreamsF16Kernel(
    const __half* __restrict__ streams_f16_txmxd, const __half* __restrict__ hc_fn_f16,
    int T, int m, int d, float rms_eps, float* __restrict__ out_part_txo, float* __restrict__ out_inv_rms_t) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  const int flat_d = m * d;
  const int out_d = 2 * m + m * m;
  const int t0 = static_cast<int>(blockIdx.x) * 16;
  if (t0 >= T || flat_d <= 0 || out_d <= 0 || out_d > 24 || (flat_d & 3) != 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;

  union SharedMhcDynBuf {
    struct {
      _Float16 s_x[16 * 64];  // 2 KiB
      _Float16 s_w[32 * 64];  // 4 KiB
    } tiles;
    float s_red[3 * 16 * 32]; // 6 KiB (wk=1,2,3 partials; total 6 KiB LDS -> 4 WGs/CU!)
  };
  alignas(16) __shared__ SharedMhcDynBuf smem;
  _Float16* s_x = smem.tiles.s_x;
  _Float16* s_w = smem.tiles.s_w;

  const int r_ld = tid >> 3;         // 0..15 for s_x (tid < 128), 0..31 for s_w
  const int k8 = (tid & 7) << 3;     // 0, 8, 16, ..., 56
  const int tg_ld = t0 + r_ld;
  const bool x_tok_valid = (tid < 128 && tg_ld < T);
  const bool w_row_valid = (r_ld < out_d);
  const __half* x_row_ptr = x_tok_valid ? (streams_f16_txmxd + static_cast<size_t>(tg_ld) * static_cast<size_t>(flat_d)) : nullptr;
  const __half* w_row_ptr = w_row_valid ? (hc_fn_f16 + static_cast<size_t>(r_ld) * static_cast<size_t>(flat_d)) : nullptr;

  const int wn = (warp >> 2) & 1;    // 0..1 (output tile 0 or 16)
  const int wk = warp & 3;           // 0..3 (K-split 0, 16, 32, 48)
  const int w_wn_row = wn * 16 + col16;
  const int k_base = wk * 16;

  F32x8 acc = {};
  float my_sq = 0.0f;

#pragma nounroll
  for (int kb = 0; kb < flat_d; kb += 64) {
    const int k_off = kb + k8;
    if (tid < 128) {
      if (x_tok_valid && k_off + 8 <= flat_d) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row_ptr + k_off);
        *reinterpret_cast<uint4*>(&s_x[r_ld * 64 + k8]) = xv;
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
        my_sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, my_sq))));
        my_sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, my_sq))));
      } else if (x_tok_valid && k_off < flat_d) {
        const int rem = flat_d - k_off;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (j < rem) {
            const __half hv = x_row_ptr[k_off + j];
            const float fv = __half2float(hv);
            my_sq = fmaf(fv, fv, my_sq);
            s_x[r_ld * 64 + k8 + j] = static_cast<_Float16>(hv);
          } else {
            s_x[r_ld * 64 + k8 + j] = static_cast<_Float16>(0.0f);
          }
        }
      } else {
        *reinterpret_cast<uint4*>(&s_x[r_ld * 64 + k8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }

    if (w_row_valid && k_off + 8 <= flat_d) {
      *reinterpret_cast<uint4*>(&s_w[r_ld * 64 + k8]) = *reinterpret_cast<const uint4*>(w_row_ptr + k_off);
    } else if (w_row_valid && k_off < flat_d) {
      const int rem = flat_d - k_off;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        s_w[r_ld * 64 + k8 + j] = (j < rem) ? static_cast<_Float16>(w_row_ptr[k_off + j]) : static_cast<_Float16>(0.0f);
      }
    } else {
      *reinterpret_cast<uint4*>(&s_w[r_ld * 64 + k8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    F16x16 a, b;
    uint4* ap = reinterpret_cast<uint4*>(&a);
    uint4* bp = reinterpret_cast<uint4*>(&b);
    const uint4* sx4 = reinterpret_cast<const uint4*>(&s_x[col16 * 64 + k_base]);
    const uint4* sw4 = reinterpret_cast<const uint4*>(&s_w[w_wn_row * 64 + k_base]);
    ap[0] = sx4[0];
    ap[1] = sx4[1];
    bp[0] = sw4[0];
    bp[1] = sw4[1];
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
    __syncthreads();
  }

  // Exact 8-lane reduction for per-token inv_rms_t[t] (threads 8*r .. 8*r+7 all belong to token r for r=0..15!).
  if (tid < 128) {
    my_sq += __shfl_xor(my_sq, 1, 32);
    my_sq += __shfl_xor(my_sq, 2, 32);
    my_sq += __shfl_xor(my_sq, 4, 32);
    if ((tid & 7) == 0 && x_tok_valid) {
      out_inv_rms_t[tg_ld] = rsqrtf(my_sq / static_cast<float>(flat_d) + rms_eps);
    }
  }

  // Combine wk=1,2,3 partials into wk=0 via reused s_red[3, 16, 32] and store out_part_txo[t, o].
  const int oc = wn * 16 + col16;
  if (wk >= 1) {
    const int base_r = (wk - 1) * (16 * 32);
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      smem.s_red[base_r + (row0 + 2 * z) * 32 + oc] = acc[z];
    }
  }
  __syncthreads();
  if (wk == 0 && oc < out_d) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int lr = row0 + 2 * z;
      const int tg = t0 + lr;
      if (tg < T) {
        const float s01 = acc[z] + smem.s_red[lr * 32 + oc];
        const float s23 = smem.s_red[(16 * 32) + lr * 32 + oc] + smem.s_red[(32 * 32) + lr * 32 + oc];
        out_part_txo[static_cast<size_t>(tg) * static_cast<size_t>(out_d) + static_cast<size_t>(oc)] = s01 + s23;
      }
    }
  }
#endif
}

void TestHeadScreenNonfiniteBlocks() {
  constexpr int n = 65, keep = kGlm5DraftQ2TopBlocks;
  std::vector<float> maxima(2 * n, -INFINITY);
  // Lane 0 of the first three waves holds a NaN and two tied maxima. Nonfinite values sort last by block ID.
  maxima[0] = NAN;
  maxima[1] = INFINITY;
  maxima[32] = maxima[64] = -1.f;
  maxima[7] = -2.f;
  // An all-nonfinite row must still select distinct blocks in ID order.
  maxima[n + 2] = NAN;
  maxima[n + 12] = INFINITY;
  DevBuf<float> peaks(maxima);
  DevBuf<int> chosen(2 * keep);
  hipLaunchKernelGGL(Glm5NextDraftQ2TopKBlocksKernel, dim3(2), dim3(256), 0, nullptr,
                     peaks.ptr, n, chosen.ptr, keep);
  HIP_CHECK(hipGetLastError());
  const std::vector<int> expected{32, 64, 7, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 7};
  CheckParity("Q2 nonfinite block order", chosen.ToHost() == expected ? 0.f : 1.f, 0.f);
}

// With more than 256 blocks, a thread holds several blocks. Neighbors in a thread are 256 blocks apart.
void TestHeadScreenManyBlocks() {
  constexpr int keep = 32;
  for (int n : {257, 1210, 2048}) {
    std::vector<float> maxima(n);
    for (int i = 0; i < n; ++i) maxima[i] = -1.f - float(i % 97);
    for (int i = 5; i < n; i += 256) maxima[i] = 2.f;
    for (int i = 9; i < n; i += 256) maxima[i] = (i / 256) % 2 ? 0.f : -0.f;
    maxima[11] = NAN;
    maxima[n - 1] = INFINITY;
    std::vector<int> expected(n);
    std::iota(expected.begin(), expected.end(), 0);
    auto rank = [&](int i) { return std::isfinite(maxima[i]) ? maxima[i] : -INFINITY; };
    std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return rank(a) > rank(b); });
    expected.resize(keep);
    DevBuf<float> peaks(maxima);
    DevBuf<int> chosen(keep);
    hipLaunchKernelGGL(Glm5NextDraftQ2TopKBlocksKernel, dim3(1), dim3(256), 0, nullptr, peaks.ptr, n, chosen.ptr, keep);
    HIP_CHECK(hipGetLastError());
    CheckParity("Q2 block order with several blocks in a thread", chosen.ToHost() == expected ? 0.f : 1.f, 0.f);
  }
}

// A different group and token in every row detects shifts between WMMA fragments and group pairs.
// With an odd block count, the last two-block workgroup owns one block.
void TestHeadScreenRows(int rows) {
  constexpr int h = 4096;
  const int vocab = 128 * rows;
  std::vector<__half> x(rows * h, __float2half(0.f)), scales(vocab * 64, __float2half(0.f));
  std::vector<uint4> codes(vocab * 64, make_uint4(~0u, ~0u, ~0u, ~0u));
  for (int r = 0; r < rows; ++r) {
    const int group = (r * 17 + 63) % 64;
    x[r * h + group * 64 + (r * 11) % 64] = __float2half(1.f);
    scales[crucible::HeadScreenFrontIndex(r * 128 + r * 7, group, vocab)] = __float2half(1.f);
  }
  DevBuf<__half> dx(x), ds(scales);
  DevBuf<uint4> dw(codes);
  DevBuf<float> maxima(rows * rows), draft(rows * vocab);
  for (int n = 1; n <= rows; ++n) {
    HIP_CHECK(hipMemset(maxima.ptr, 0xff, maxima.count * sizeof(float)));
    HIP_CHECK(hipMemset(draft.ptr, 0xff, draft.count * sizeof(float)));
    detail::LaunchFrontHeadQ2(dw.ptr, ds.ptr, dx.ptr, n, vocab, maxima.ptr, draft.ptr, nullptr);
    const auto scores = draft.ToHost();
    const auto peaks = maxima.ToHost();
    for (int r = 0; r < n; ++r) {
      for (int i = 0; i < vocab; ++i) {
        const float expected = i == r * 128 + r * 7 ? 1.5f : 0.f;
        if (scores[r * vocab + i] != expected) {
          std::fprintf(stderr, "Q2 rows=%d row=%d token=%d: expected %g, got %.9g\n", n, r, i, expected,
                       scores[r * vocab + i]);
          std::exit(1);
        }
      }
      for (int g = 0; g < rows; ++g) {
        if (peaks[r * rows + g] != (r == g ? 1.5f : 0.f)) throw std::runtime_error("wrong Q2 block");
      }
    }
  }
}

// Reuse the same workspace across widths so stale scores or unreleased split counters change the next answer.
void TestTargetHead() {
  constexpr int h = 4096, vocab = 16384, rows = 16;
  std::mt19937 rng(583);
  std::vector<uint32_t> tiles(size_t(vocab) * h / 256 * 48);
  for (auto& word : tiles) word = rng();
  DevBuf<uint32_t> w(tiles);
  DevBuf<__half> su(std::vector<__half>(h, __float2half(.10f)));
  // Each fourth block has a positive maximum. The rest tie at zero and must sort by block ID.
  std::vector<__half> svh(vocab, __float2half(0.f));
  for (int j = 0; j < vocab; ++j) if ((j / 128) % 4 == 3) svh[j] = __float2half(.10f);
  DevBuf<__half> sv(svh);
  Glm5NextDeviceWeights dw;
  dw.lm_head = {h, vocab, 6, w.ptr, su.ptr, sv.ptr};
  DevBuf<uint4> q2(size_t(vocab) * 64);
  DevBuf<__half> scales(size_t(vocab) * 64);
  dw.draft_head_q2_words = q2.ptr;
  dw.draft_head_q2_scales = scales.ptr;
  dw.draft_head_q2_vocab = vocab;
  dw.head_mode = Glm5NextHeadMode::kOn;
  hipLaunchKernelGGL(Glm5NextBuildDraftHeadQ2Kernel, dim3(vocab / 128), dim3(256), 0, nullptr,
                     w.ptr, sv.ptr, vocab, q2.ptr, scales.ptr, true);
  DevBuf<float> x(RandVec(rng, rows * h)), ref(rows * vocab), got(rows * vocab), partial(1 << 20);
  DevBuf<__half> xh(rows * h);
  DevBuf<unsigned> done(1024);
  HIP_CHECK(hipMemset(done.ptr, 0, done.count * sizeof(unsigned)));
  Glm5NextExl3Scratch sc;
  sc.max_in_io = h;
  sc.max_io = 128 * done.count;
  sc.exl3_r = rows;
  sc.xh = xh.ptr;
  sc.partial_elems = partial.count;
  sc.partial = partial.ptr;
  sc.done = done.ptr;
  for (int r = 0; r < rows; ++r) {
    LaunchGlm5NextLinear(dw.lm_head, x.ptr + h * r, 1, vocab, ref.ptr + vocab * r, sc, nullptr, true);
  }
  const auto expected = ref.ToHost();
  float max_error = 0;
  for (int n = 1; n <= rows; ++n) {
    for (int blocks : {32, 64}) {
      HIP_CHECK(hipMemset(got.ptr, 0x7f, got.count * sizeof(float)));
      const bool used = detail::LaunchGlm5NextHeadQ2(dw, x.ptr, n, vocab, got.ptr, sc, nullptr, blocks);
      if (used == crucible::NumericsExact()) throw std::runtime_error("wrong target head mode");
      if (!used) continue;
      const auto result = got.ToHost();
      for (int r = 0; r < n; ++r) {
        int count = 0;
        for (int j = 0; j < vocab; ++j) {
          const int i = r * vocab + j;
          const int block = j / 128;
          const bool expected_block = block % 4 == 3 || (blocks == 64 && block - block / 4 < 32);
          if (!expected_block && result[i] == -INFINITY) continue;
          if (!expected_block) throw std::runtime_error("wrong target block");
          if (!std::isfinite(result[i]) || !std::isfinite(expected[i])) throw std::runtime_error("nonfinite score");
          max_error = std::max(max_error, std::fabs(result[i] - expected[i]));
          ++count;
        }
        if (count != blocks * 128) throw std::runtime_error("wrong rescore count");
      }
    }
  }
  if (detail::LaunchGlm5NextHeadQ2(dw, x.ptr, rows + 1, vocab, got.ptr, sc, nullptr, 32))
    throw std::runtime_error("oversized screen");
  for (unsigned counter : done.ToHost()) if (counter) throw std::runtime_error("stale rescore counter");
  CheckParity("target K6 rescore, R=1..16", max_error, 5.0e-5f);
}

void TestPrefillProjections(std::mt19937& rng) {
  for (int rows = 1; rows <= 4224; ++rows) {
    const bool full = rows >= 256 && rows <= 4096 && rows % 128 == 0;
    if (Glm5NextFullProjectionRows(rows) != full) {
      std::fprintf(stderr, "FAIL: full projection tile guard, rows=%d\n", rows);
      std::exit(1);
    }
  }
  constexpr int T = 256, H = 4096, D = 256, R = 512, Heads = 64;
  auto half = [&](size_t count) {
    std::vector<__half> result(count);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (auto& v : result) v = __float2half(dist(rng));
    return result;
  };
  DevBuf<__half> w(half(Heads * D * R)), latent(half(T * Heads * R));
  {
    DevBuf<uint16_t> ref(T * Heads * R), got(T * Heads * R);
    hipLaunchKernelGGL(Glm5NextMlaAbsorbQWmmaBf16Kernel<true>, dim3(R / 128, T / 64, Heads), dim3(256), 0, nullptr,
                       latent.ptr, w.ptr, T, Heads, D, R, ref.ptr);
    LaunchMlaAbsorbFull(latent.ptr, w.ptr, T, got.ptr, nullptr);
    CheckPrefillBits("MLA full Q, BF16 bits", ref, got);
  }
  {
    DevBuf<float> ref(T * Heads * D), got(T * Heads * D);
    hipLaunchKernelGGL(Glm5NextMlaUnabsorbVWmmaF16Kernel, dim3(D / 128, T / 64, Heads), dim3(256), 0, nullptr,
                       latent.ptr, w.ptr, T, Heads, D, R, ref.ptr);
    LaunchMlaValueFull(latent.ptr, w.ptr, T, got.ptr, nullptr);
    CheckPrefillBits("MLA full V, FP32 bits", ref, got);
  }
  DevBuf<float> x(RandVec(rng, T * H));
  {
    DevBuf<float> ref(T * 288), got(T * 288);
    hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, dim3(3, T / 64), dim3(256), 0, nullptr,
                       w.ptr, x.ptr, T, 288, H, ref.ptr);
    LaunchRouterFull(x.ptr, w.ptr, T, got.ptr, nullptr);
    CheckPrefillBits("Router 288 logits, FP32 bits", ref, got);
  }
  for (int n : {32, 64}) {
    DevBuf<float> ref(T * (n + 256)), got(T * (n + 256));
    hipLaunchKernelGGL(Glm5NextKdaFgaBProjWmmaF16Kernel, dim3(T / 32), dim3(256), 0, nullptr,
                       w.ptr, w.ptr + n * H, w.ptr + (n + 128) * H, x.ptr, T, H, n, 128, 128,
                       ref.ptr, ref.ptr + T * n, ref.ptr + T * (n + 128));
    LaunchTripleFull(x.ptr, w.ptr, w.ptr + n * H, w.ptr + (n + 128) * H, T, n,
                     got.ptr, got.ptr + T * n, got.ptr + T * (n + 128), nullptr);
    CheckPrefillBits(n == 32 ? "DSA projection bits" : "KDA projection bits", ref, got);
  }
  // Compare the indexer with individual projections across the WMMA threshold and at a full tile.
  for (int rows : {31, 32, 33, T}) {
    auto check_indexer = [&](int heads, int dim, const char* name) {
      DevBuf<float> ref(rows * (heads + 2 * dim)), got(rows * (heads + 2 * dim));
      Glm5NextProjectionMatrices b{{w.ptr, w.ptr + 32 * H, w.ptr + 160 * H},
                                   {got.ptr, got.ptr + rows * heads, got.ptr + rows * (heads + dim)},
                                   {heads, dim, dim}};
      detail::LaunchDsaIndexProjections(x.ptr, rows, H, b, nullptr, /*exact_decode=*/false);
      float* dst = ref.ptr;
      for (int i = 0; i < 3; ++i) {
        const int width = b.width[i];
        if (!width) continue;
        if (rows < 32 || crucible::NumericsExact()) {
          hipLaunchKernelGGL(Glm5NextLinearBiasF16LdsKernel<16>, dim3(width / 4, (rows + 15) / 16), dim3(128), 0, nullptr,
                             b.w[i], nullptr, x.ptr, rows, width, H, dst);
        } else {
          hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, dim3(1, (rows + 63) / 64), dim3(256), 0, nullptr,
                             b.w[i], x.ptr, rows, width, H, dst);
        }
        dst += rows * width;
      }
      char label[64];
      std::snprintf(label, sizeof(label), "%s T=%d", name, rows);
      CheckPrefillBits(label, ref, got);
    };
    check_indexer(32, 128, "DSA weights, key and gate bits");
    check_indexer(0, 128, "DSA key and gate bits");
    check_indexer(32, 0, "DSA shared key, weights bits");
  }
}

void TestPrefillProjectionBounds(std::mt19937& rng) {
  constexpr int H = 4096;
  auto rand_half = [&](size_t count) {
    std::vector<__half> result(count);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (auto& v : result) v = __float2half(dist(rng));
    return result;
  };
  // T=17 crosses the model's T>=17 F16-stream branch and exercises the partial 16-token block tail.
  {
    const int T = 17, m = 4, d = 4096, out_d = 24, flat = m * d;
    const auto hst = rand_half(size_t(T) * flat), hfn = rand_half(size_t(out_d) * flat);
    std::vector<float> fst(hst.size());
    for (size_t i = 0; i < hst.size(); ++i) fst[i] = __half2float(hst[i]);
    const std::vector<float> scale{0.5f, 0.5f, 0.8f};
    const auto base = RandVec(rng, out_d, -0.5f, 0.5f), norm_w = RandVec(rng, d, 0.7f, 1.3f);
    DevBuf<__half> d_st(hst), d_fn(hfn);
    DevBuf<float> d_fst(fst), d_scale(scale), d_base(base), d_nw(norm_w);
    DevBuf<float> ref_part(size_t(T) * out_d), ref_inv(T), got_part(size_t(T) * out_d), got_inv(T);
    hipLaunchKernelGGL(ReferenceMhcDynamicStreamsF16Kernel, dim3((T + 15) / 16), dim3(256), 0, nullptr, d_st.ptr,
                       d_fn.ptr, T, m, d, 1e-5f, ref_part.ptr, ref_inv.ptr);
    hipLaunchKernelGGL(Glm5NextMhcDynamicCoeffsF16SinglePassStreamsF16Kernel, dim3((T + 15) / 16), dim3(256), 0,
                       nullptr, d_st.ptr, d_fn.ptr, T, m, d, 1e-5f, got_part.ptr, got_inv.ptr);
    CheckPrefillBits("mHC F16-streams dyn part T=17 d=4096", ref_part, got_part);
    CheckPrefillBits("mHC F16-streams dyn inv_rms T=17 d=4096", ref_inv, got_inv);
    DevBuf<float> ref_pre(T * 4), ref_post(T * 4), ref_res(T * 16), ref_sn(size_t(T) * d);
    DevBuf<float> got_pre(T * 4), got_post(T * 4), got_res(T * 16), got_sn(size_t(T) * d);
    hipLaunchKernelGGL(Glm5NextMhcSinkhornPreMixNormStreamsF16Kernel, dim3(T), dim3(256), 0, nullptr, d_st.ptr,
                       got_part.ptr, got_inv.ptr, d_scale.ptr, d_base.ptr, d_nw.ptr, T, d, 20, 1e-6f, 1e-5f,
                       got_pre.ptr, got_post.ptr, got_res.ptr, got_sn.ptr);
    hipLaunchKernelGGL(Glm5NextMhcSinkhornPreMixNormKernel, dim3(T), dim3(256), 0, nullptr, d_fst.ptr, got_part.ptr,
                       got_inv.ptr, d_scale.ptr, d_base.ptr, d_nw.ptr, T, m, d, 1, 20, 1e-6f, 1e-5f, ref_pre.ptr,
                       ref_post.ptr, ref_res.ptr, ref_sn.ptr);
    CheckPrefillBits("mHC F16-streams sink h_pre T=17 d=4096", ref_pre, got_pre);
    CheckPrefillBits("mHC F16-streams sink h_post T=17 d=4096", ref_post, got_post);
    CheckPrefillBits("mHC F16-streams sink h_res T=17 d=4096", ref_res, got_res);
    CheckPrefillBits("mHC F16-streams sink norm T=17 d=4096", ref_sn, got_sn);
  }
  {
    constexpr int Heads = 64, Dq = 256, Dv = 256, R = 512;
    const auto wuk = rand_half(size_t(Heads) * Dq * R), wuv = rand_half(size_t(Heads) * Dv * R);
    DevBuf<__half> d_wuk(wuk), d_wuv(wuv);
    for (int T : {129, 256}) {
      const auto q = rand_half(size_t(T) * Heads * Dq), olat = rand_half(size_t(T) * Heads * R);
      DevBuf<__half> d_q(q), d_olat(olat), d_qhm(q.size()), d_ohm(olat.size());
      DevBuf<uint16_t> ref_q(size_t(T) * Heads * R), got_q(size_t(T) * Heads * R);
      const dim3 qg(R / 128, (T + 63) / 64, Heads);
      hipLaunchKernelGGL(Glm5NextMlaAbsorbQWmmaBf16Kernel<true>, qg, dim3(256), 0, nullptr, d_q.ptr, d_wuk.ptr, T,
                         Heads, Dq, R, ref_q.ptr);
      LaunchMlaTransposeHeadMajor256(d_q.ptr, d_qhm.ptr, T, Heads, nullptr);
      LaunchMlaAbsorbHeadMajorFull(d_qhm.ptr, d_wuk.ptr, T, got_q.ptr, nullptr);
      char label[64];
      std::snprintf(label, sizeof(label), "MLA head-major Q T=%d, BF16 bits", T);
      CheckPrefillBits(label, ref_q, got_q);
      DevBuf<float> ref_v(size_t(T) * Heads * Dv), got_v(size_t(T) * Heads * Dv);
      const dim3 vg(Dv / 128, (T + 63) / 64, Heads);
      hipLaunchKernelGGL(Glm5NextMlaUnabsorbVWmmaF16Kernel, vg, dim3(256), 0, nullptr, d_olat.ptr, d_wuv.ptr, T, Heads,
                         Dv, R, ref_v.ptr);
      LaunchMlaTransposeHeadMajor512(d_olat.ptr, d_ohm.ptr, T, Heads, nullptr);
      LaunchMlaValueHeadMajorFull(d_ohm.ptr, d_wuv.ptr, T, got_v.ptr, nullptr);
      std::snprintf(label, sizeof(label), "MLA head-major V T=%d, FP32 bits", T);
      CheckPrefillBits(label, ref_v, got_v);
    }
  }
  {
    constexpr int E = 288;
    const auto w = rand_half(size_t(E) * H);
    DevBuf<__half> d_w(w);
    for (int T : {33, 256}) {
      const auto x = RandVec(rng, size_t(T) * H);
      DevBuf<float> d_x(x), ref(size_t(T) * E), got(size_t(T) * E);
      hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, dim3(3, (T + 63) / 64), dim3(256), 0, nullptr, d_w.ptr, d_x.ptr,
                         T, E, H, ref.ptr);
      LaunchRouterRows(d_x.ptr, d_w.ptr, T, got.ptr, nullptr);
      char label[64];
      std::snprintf(label, sizeof(label), "RouterRows T=%d, FP32 bits", T);
      CheckPrefillBits(label, ref, got);
    }
  }
  for (int first_width : {32, 64}) {
    const auto w0 = rand_half(size_t(first_width) * H), w1 = rand_half(size_t(128) * H),
               w2 = rand_half(size_t(128) * H);
    DevBuf<__half> d_w0(w0), d_w1(w1), d_w2(w2);
    for (int T : {33, 256}) {
      const auto x = RandVec(rng, size_t(T) * H);
      DevBuf<float> d_x(x), ref0(size_t(T) * first_width), ref1(size_t(T) * 128), ref2(size_t(T) * 128);
      DevBuf<float> got0(size_t(T) * first_width), got1(size_t(T) * 128), got2(size_t(T) * 128);
      hipLaunchKernelGGL(Glm5NextKdaFgaBProjWmmaF16Kernel, dim3((T + 31) / 32), dim3(256), 0, nullptr, d_w0.ptr,
                         d_w1.ptr, d_w2.ptr, d_x.ptr, T, H, first_width, 128, 128, ref0.ptr, ref1.ptr, ref2.ptr);
      LaunchTripleRows(d_x.ptr, d_w0.ptr, d_w1.ptr, d_w2.ptr, T, first_width, got0.ptr, got1.ptr, got2.ptr, nullptr);
      char label[64];
      std::snprintf(label, sizeof(label), "TripleRows first=%d T=%d o0 bits", first_width, T);
      CheckPrefillBits(label, ref0, got0);
      std::snprintf(label, sizeof(label), "TripleRows first=%d T=%d o1 bits", first_width, T);
      CheckPrefillBits(label, ref1, got1);
      std::snprintf(label, sizeof(label), "TripleRows first=%d T=%d o2 bits", first_width, T);
      CheckPrefillBits(label, ref2, got2);
    }
  }
}

void TestMhcParity(std::mt19937& rng) {
  const int T = 3;
  const int m = 4;
  const int d = 64;
  const int out_d = 2 * m + m * m;
  const int iters = 20;
  const float hc_eps = 1e-6f;
  const float rms_eps = 1e-5f;

  const auto streams = RandVec(rng, static_cast<size_t>(T * m * d));
  const auto sublayer = RandVec(rng, static_cast<size_t>(T * d));
  const auto hc_fn = RandVec(rng, static_cast<size_t>(out_d * m * d), -0.2f, 0.2f);
  const std::vector<float> hc_scale = {0.7f, 0.8f, 1.3f};
  const auto hc_base = RandVec(rng, static_cast<size_t>(out_d), -1.5f, 1.5f);

  std::vector<float> cpu_pre(static_cast<size_t>(T * m)), cpu_post(static_cast<size_t>(T * m)), cpu_res(static_cast<size_t>(T * m * m));
  std::vector<float> cpu_mix(static_cast<size_t>(T * d)), cpu_out(static_cast<size_t>(T * m * d));
  for (int t = 0; t < T; ++t) {
    const MhcCoeffs c = MhcComputeDynamicCoeffs(streams.data() + static_cast<size_t>(t * m * d), m, d, hc_fn.data(),
                                                hc_scale.data(), hc_base.data(), iters, hc_eps, rms_eps);
    std::copy(c.h_pre.begin(), c.h_pre.end(), cpu_pre.begin() + t * m);
    std::copy(c.h_post.begin(), c.h_post.end(), cpu_post.begin() + t * m);
    std::copy(c.h_res.begin(), c.h_res.end(), cpu_res.begin() + t * m * m);
    MhcPreMix(streams.data() + static_cast<size_t>(t * m * d), c.h_pre.data(), m, d, cpu_mix.data() + static_cast<size_t>(t * d));
    MhcPostResUpdate(streams.data() + static_cast<size_t>(t * m * d), sublayer.data() + static_cast<size_t>(t * d), c.h_res.data(),
                     c.h_post.data(), m, d, cpu_out.data() + static_cast<size_t>(t * m * d));
  }

  DevBuf<float> d_streams(streams), d_sub(sublayer), d_fn(hc_fn), d_sc(hc_scale), d_base(hc_base);
  DevBuf<float> d_pre(static_cast<size_t>(T * m)), d_post(static_cast<size_t>(T * m)), d_res(static_cast<size_t>(T * m * m));
  DevBuf<float> d_mix(static_cast<size_t>(T * d)), d_out(static_cast<size_t>(T * m * d));

  hipLaunchKernelGGL(Glm5NextMhcDynamicCoeffsKernel, dim3(T), dim3(256), 0, nullptr,
                     d_streams.ptr, d_fn.ptr, d_sc.ptr, d_base.ptr, T, m, d, iters, hc_eps, rms_eps,
                     d_pre.ptr, d_post.ptr, d_res.ptr);
  hipLaunchKernelGGL(Glm5NextMhcPreMixKernel, dim3(T), dim3(256), 0, nullptr,
                     d_streams.ptr, d_pre.ptr, T, m, d, d_mix.ptr);
  hipLaunchKernelGGL(Glm5NextMhcPostResUpdateKernel, dim3(T * m), dim3(256), 0, nullptr,
                     d_streams.ptr, d_sub.ptr, d_res.ptr, d_post.ptr, T, m, d, d_out.ptr);
  HIP_CHECK(hipDeviceSynchronize());

  CheckParity("mHC dynamic h_pre", MaxAbsDiff(cpu_pre, d_pre.ToHost()), 1e-5f);
  CheckParity("mHC dynamic h_post", MaxAbsDiff(cpu_post, d_post.ToHost()), 1e-5f);
  CheckParity("mHC dynamic h_res (20-iter)", MaxAbsDiff(cpu_res, d_res.ToHost()), 1e-5f);
  CheckParity("mHC PreMix", MaxAbsDiff(cpu_mix, d_mix.ToHost()), 1e-5f);
  CheckParity("mHC PostResUpdate", MaxAbsDiff(cpu_out, d_out.ToHost()), 1e-5f);

  // Extreme dynamic-range Sinkhorn test: row 0 has 800, other rows 0 (must not underflow).
  std::vector<float> ext(16, 0.0f);
  ext[0] = 800.0f;
  std::vector<float> cpu_ext(16);
  SinkhornKnopp(ext.data(), 4, 20, 1e-6f, cpu_ext.data());
  DevBuf<float> d_ext(ext), d_ext_out(16);
  hipLaunchKernelGGL(Glm5NextSinkhornKernel, dim3(1), dim3(32), 0, nullptr, d_ext.ptr, 1, 4, 20, 1e-6f, d_ext_out.ptr);
  HIP_CHECK(hipDeviceSynchronize());
  CheckParity("mHC Sinkhorn extreme [800,0,0,0]", MaxAbsDiff(cpu_ext, d_ext_out.ToHost()), 1e-6f);
}

void TestKdaParity(std::mt19937& rng) {
  const int channels = 96;
  const int kernel = 4;
  auto conv_state_cpu = RandVec(rng, size_t((kernel - 1) * channels));
  auto conv_w = RandVec(rng, static_cast<size_t>(channels * kernel));
  auto conv_b = RandVec(rng, static_cast<size_t>(channels));
  auto x = RandVec(rng, static_cast<size_t>(channels));
  std::vector<float> conv_out_cpu(static_cast<size_t>(channels));

  DevBuf<float> d_cs(conv_state_cpu), d_cw(conv_w), d_cb(conv_b), d_x(x), d_co(static_cast<size_t>(channels));
  CausalShortConv1dStep(x.data(), conv_w.data(), conv_b.data(), channels, kernel, true, conv_state_cpu.data(),
                        conv_out_cpu.data());
  hipLaunchKernelGGL(Glm5NextKdaShortConvStepKernel, dim3((channels + 255) / 256), dim3(256), 0, nullptr,
                     d_x.ptr, d_cw.ptr, d_cb.ptr, channels, kernel, 1, d_cs.ptr, d_co.ptr);
  HIP_CHECK(hipDeviceSynchronize());
  CheckParity("KDA short conv4 + SiLU", MaxAbsDiff(conv_out_cpu, d_co.ToHost()), 1e-5f);
  CheckParity("KDA conv state shift", MaxAbsDiff(conv_state_cpu, d_cs.ToHost()), 1e-6f);

  const int T = 6;
  const int H = 4;
  const int D = 32;
  const float scale = 1.0f / std::sqrt(float(D));
  const auto Q = RandVec(rng, static_cast<size_t>(T * H * D), -0.3f, 0.3f);
  const auto K = RandVec(rng, static_cast<size_t>(T * H * D), -0.3f, 0.3f);
  const auto V = RandVec(rng, static_cast<size_t>(T * H * D), -0.3f, 0.3f);
  const auto F = RandVec(rng, static_cast<size_t>(T * H * D), -2.0f, 3.0f);
  const auto A_log = RandVec(rng, static_cast<size_t>(H), -1.0f, 1.0f);
  const auto dt_bias = RandVec(rng, static_cast<size_t>(H * D), -0.5f, 0.5f);
  const auto Beta = RandVec(rng, static_cast<size_t>(T * H), 0.05f, 0.4f);

  std::vector<float> cpu_ld(static_cast<size_t>(T * H * D));
  for (int t = 0; t < T; ++t) {
    for (int h = 0; h < H; ++h) {
      for (int d = 0; d < D; ++d) {
        const size_t idx = (static_cast<size_t>(t * H + h)) * static_cast<size_t>(D) + static_cast<size_t>(d);
        cpu_ld[idx] = KdaLogDecay(F[idx], A_log[static_cast<size_t>(h)], dt_bias[static_cast<size_t>(h * D + d)], -5.0f);
      }
    }
  }
  DevBuf<float> d_F(F), d_A(A_log), d_dt(dt_bias), d_ld(static_cast<size_t>(T * H * D));
  hipLaunchKernelGGL(Glm5NextKdaLogDecayKernel, dim3((T * H * D + 255) / 256), dim3(256), 0, nullptr,
                     d_F.ptr, d_A.ptr, d_dt.ptr, T, H, D, 0, -5.0f, d_ld.ptr);
  HIP_CHECK(hipDeviceSynchronize());
  CheckParity("KDA log_decay (-5.0 floor)", MaxAbsDiff(cpu_ld, d_ld.ToHost()), 1e-5f);

  // Compare GPU Prefill vs GPU step-by-step Decode vs CPU KdaChunkwiseForward!
  std::vector<float> cpu_state(static_cast<size_t>(H * D * D), 0.0f);
  std::vector<float> cpu_out(static_cast<size_t>(T * H * D), 0.0f);
  for (int h = 0; h < H; ++h) {
    std::vector<float> qh(static_cast<size_t>(T * D)), kh(static_cast<size_t>(T * D)), vh(static_cast<size_t>(T * D)), ldh(static_cast<size_t>(T * D)), bh(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
      bh[static_cast<size_t>(t)] = Beta[static_cast<size_t>(t * H + h)];
      for (int d = 0; d < D; ++d) {
        const size_t src = (static_cast<size_t>(t * H + h)) * static_cast<size_t>(D) + static_cast<size_t>(d);
        qh[static_cast<size_t>(t * D + d)] = Q[src];
        kh[static_cast<size_t>(t * D + d)] = K[src];
        vh[static_cast<size_t>(t * D + d)] = V[src];
        ldh[static_cast<size_t>(t * D + d)] = cpu_ld[src];
      }
    }
    std::vector<float> oh(static_cast<size_t>(T * D), 0.0f);
    KdaChunkwiseForward(qh.data(), kh.data(), vh.data(), ldh.data(), bh.data(), T, D, 3, scale,
                        cpu_state.data() + static_cast<size_t>(h * D * D), oh.data());
    for (int t = 0; t < T; ++t) {
      for (int d = 0; d < D; ++d) {
        cpu_out[(static_cast<size_t>(t * H + h)) * static_cast<size_t>(D) + static_cast<size_t>(d)] = oh[static_cast<size_t>(t * D + d)];
      }
    }
  }

  DevBuf<float> d_Q(Q), d_K(K), d_V(V), d_B(Beta);
  DevBuf<float> d_state_pf(std::vector<float>(static_cast<size_t>(H * D * D), 0.0f));
  DevBuf<float> d_out_pf(static_cast<size_t>(T * H * D));
  hipLaunchKernelGGL(Glm5NextKdaPrefillKernel, dim3(H), dim3(128), 0, nullptr,
                     d_Q.ptr, d_K.ptr, d_V.ptr, d_ld.ptr, d_B.ptr, T, H, D, scale, d_state_pf.ptr, d_out_pf.ptr);

  DevBuf<float> d_state_dec(std::vector<float>(static_cast<size_t>(H * D * D), 0.0f));
  DevBuf<float> d_out_dec(static_cast<size_t>(T * H * D));
  for (int t = 0; t < T; ++t) {
    const size_t off = static_cast<size_t>(t * H * D);
    hipLaunchKernelGGL(Glm5NextKdaDecodeStepKernel, dim3(H), dim3(128), 0, nullptr,
                       d_Q.ptr + off, d_K.ptr + off, d_V.ptr + off, d_ld.ptr + off, d_B.ptr + static_cast<size_t>(t * H),
                       H, D, scale, d_state_dec.ptr, d_out_dec.ptr + off);
  }
  HIP_CHECK(hipDeviceSynchronize());

  CheckParity("KDA Prefill out vs CPU WY", MaxAbsDiff(cpu_out, d_out_pf.ToHost()), 1e-5f);
  CheckParity("KDA Prefill state vs CPU WY", MaxAbsDiff(cpu_state, d_state_pf.ToHost()), 1e-5f);
  CheckParity("KDA Decode == Prefill out", MaxAbsDiff(d_out_pf.ToHost(), d_out_dec.ToHost()), 1e-6f);
  CheckParity("KDA Decode == Prefill state", MaxAbsDiff(d_state_pf.ToHost(), d_state_dec.ToHost()), 1e-6f);
}

void TestMlaDsaFp8Parity(std::mt19937& rng) {
  const int L = 18;
  const int R = 64;
  const int H = 4;
  const int Dq = 32;
  const int Dv = 32;
  const auto c_kv = RandVec(rng, static_cast<size_t>(L * R), -1.5f, 1.5f);

  // 1. FP8 E4M3FN latent KV quantize/dequantize bit-exact parity.
  std::vector<uint8_t> cpu_codes(static_cast<size_t>(L * R));
  std::vector<float> cpu_scales(static_cast<size_t>(L)), cpu_deq(static_cast<size_t>(L * R));
  for (int t = 0; t < L; ++t) {
    QuantizeLatentKvFp8(c_kv.data() + static_cast<size_t>(t * R), R, cpu_codes.data() + static_cast<size_t>(t * R), &cpu_scales[static_cast<size_t>(t)]);
    DequantizeLatentKvFp8(cpu_codes.data() + static_cast<size_t>(t * R), cpu_scales[static_cast<size_t>(t)], R, cpu_deq.data() + static_cast<size_t>(t * R));
  }
  DevBuf<float> d_ckv(c_kv), d_scales(static_cast<size_t>(L)), d_deq(static_cast<size_t>(L * R));
  DevBuf<uint8_t> d_codes(static_cast<size_t>(L * R));
  hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(L), dim3(256), 0, nullptr,
                     d_ckv.ptr, L, R, d_codes.ptr, d_scales.ptr);
  hipLaunchKernelGGL(Glm5NextFp8LatentDequantKernel, dim3(L), dim3(256), 0, nullptr,
                     d_codes.ptr, d_scales.ptr, L, R, d_deq.ptr);
  HIP_CHECK(hipDeviceSynchronize());
  const auto gpu_codes = d_codes.ToHost();
  int code_mismatches = 0;
  for (size_t i = 0; i < cpu_codes.size(); ++i) {
    if (cpu_codes[i] != gpu_codes[i]) ++code_mismatches;
  }
  CheckParity("FP8 E4M3FN code mismatches", float(code_mismatches), 0.0f);
  CheckParity("FP8 E4M3FN dequant vs CPU", MaxAbsDiff(cpu_deq, d_deq.ToHost()), 1e-6f);

  // 2. NoPE MLA Absorbed Decode (FP32 & FP8) vs Decompressed Prefill vs CPU!
  const auto q = RandVec(rng, static_cast<size_t>(H * Dq));
  const auto w_uk = RandVec(rng, static_cast<size_t>(H * Dq * R), -0.2f, 0.2f);
  const auto w_uv = RandVec(rng, static_cast<size_t>(H * Dv * R), -0.2f, 0.2f);
  const std::vector<int> sel = {0, 2, 5, 7, 11, 14, 15, 16, 17};

  std::vector<float> cpu_dec(static_cast<size_t>(H * Dv)), cpu_abs_fp8(static_cast<size_t>(H * Dv));
  MlaDecompressedAttention(q.data(), c_kv.data(), w_uk.data(), w_uv.data(), H, Dq, Dv, R, sel, cpu_dec.data());
  MlaAbsorbedDecode(q.data(), cpu_deq.data(), w_uk.data(), w_uv.data(), H, Dq, Dv, R, sel, cpu_abs_fp8.data());

  DevBuf<float> d_q(q), d_wuk(w_uk), d_wuv(w_uv);
  DevBuf<int> d_sel(sel);
  DevBuf<float> d_out_abs(static_cast<size_t>(H * Dv)), d_out_dec(static_cast<size_t>(H * Dv)), d_out_fp8(static_cast<size_t>(H * Dv));

  hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeKernel, dim3(H), dim3(256), 0, nullptr,
                     d_q.ptr, d_ckv.ptr, nullptr, nullptr, d_wuk.ptr, d_wuv.ptr, d_sel.ptr, int(sel.size()),
                     H, Dq, Dv, R, d_out_abs.ptr);
  hipLaunchKernelGGL(Glm5NextMlaDecompressedKernel, dim3(H), dim3(256), 0, nullptr,
                     d_q.ptr, d_ckv.ptr, d_wuk.ptr, d_wuv.ptr, d_sel.ptr, int(sel.size()),
                     H, Dq, Dv, R, d_out_dec.ptr);
  hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeKernel, dim3(H), dim3(256), 0, nullptr,
                     d_q.ptr, nullptr, d_codes.ptr, d_scales.ptr, d_wuk.ptr, d_wuv.ptr, d_sel.ptr, int(sel.size()),
                     H, Dq, Dv, R, d_out_fp8.ptr);
  HIP_CHECK(hipDeviceSynchronize());

  CheckParity("MLA Absorbed FP32 vs CPU", MaxAbsDiff(cpu_dec, d_out_abs.ToHost()), 1e-5f);
  CheckParity("MLA Decompressed vs CPU", MaxAbsDiff(cpu_dec, d_out_dec.ToHost()), 1e-5f);
  CheckParity("MLA Absorbed == Decompressed", MaxAbsDiff(d_out_abs.ToHost(), d_out_dec.ToHost()), 1e-5f);
  CheckParity("MLA Absorbed native FP8 vs CPU", MaxAbsDiff(cpu_abs_fp8, d_out_fp8.ToHost()), 1e-5f);

  // 3. DSA Interleaved RoPE + kpool=4 compression + block scoring.
  const int idx_h = 4;
  const int idx_d = 32;
  const int kpool = 4;
  const int n_blocks = (L + kpool - 1) / kpool;
  auto k_idx = RandVec(rng, static_cast<size_t>(L * idx_d));
  std::vector<int> pos(static_cast<size_t>(L));
  std::iota(pos.begin(), pos.end(), 0);
  auto k_idx_cpu = k_idx;
  for (int t = 0; t < L; ++t) ApplyInterleavedRope(k_idx_cpu.data() + static_cast<size_t>(t * idx_d), idx_d, pos[static_cast<size_t>(t)], 10000.0f);

  DevBuf<float> d_kidx(k_idx);
  DevBuf<int> d_pos(pos);
  hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(L), dim3(128), 0, nullptr,
                     d_kidx.ptr, d_pos.ptr, L, idx_d, 10000.0f);
  HIP_CHECK(hipDeviceSynchronize());
  CheckParity("DSA Interleaved RoPE", MaxAbsDiff(k_idx_cpu, d_kidx.ToHost()), 1e-5f);

  const auto ape = RandVec(rng, static_cast<size_t>(kpool * idx_d));
  const auto gate_scores = RandVec(rng, static_cast<size_t>(L * idx_d), -1.0f, 1.0f);
  std::vector<float> cpu_pool(static_cast<size_t>(n_blocks * idx_d));
  for (int b = 0; b < n_blocks; ++b) {
    const int t0 = b * kpool;
    const int cnt = std::min(kpool, L - t0);
    DsaIndexerCompressBlock(k_idx_cpu.data() + static_cast<size_t>(t0 * idx_d),
                            gate_scores.data() + static_cast<size_t>(t0 * idx_d), ape.data(), cnt, idx_d,
                            cpu_pool.data() + static_cast<size_t>(b * idx_d));
  }
  DevBuf<float> d_ape(ape), d_gate(gate_scores), d_pool(static_cast<size_t>(n_blocks * idx_d));
  hipLaunchKernelGGL(Glm5NextDsaCompressBlocksKernel, dim3(n_blocks), dim3(128), 0, nullptr,
                     d_kidx.ptr, d_gate.ptr, d_ape.ptr, L, kpool, idx_d, d_pool.ptr);
  HIP_CHECK(hipDeviceSynchronize());
  CheckParity("DSA kpool=4 gate compression", MaxAbsDiff(cpu_pool, d_pool.ToHost()), 1e-5f);

  const auto q_idx = RandVec(rng, static_cast<size_t>(idx_h * idx_d));
  const auto w_proj = RandVec(rng, static_cast<size_t>(idx_h), 0.1f, 1.0f);
  const double inv_sqrt_d = 1.0 / std::sqrt(double(idx_d));
  const double inv_sqrt_h = 1.0 / std::sqrt(double(idx_h));
  std::vector<float> cpu_scores(static_cast<size_t>(n_blocks));
  for (int b = 0; b < n_blocks; ++b) {
    double s = 0.0;
    for (int h = 0; h < idx_h; ++h) {
      double dot = 0.0;
      for (int d = 0; d < idx_d; ++d) dot += double(q_idx[static_cast<size_t>(h * idx_d + d)]) * double(cpu_pool[static_cast<size_t>(b * idx_d + d)]);
      const double scaled = dot * inv_sqrt_d;
      if (scaled > 0.0) s += (double(w_proj[static_cast<size_t>(h)]) * inv_sqrt_h) * scaled;
    }
    cpu_scores[static_cast<size_t>(b)] = float(s);
  }
  DevBuf<float> d_qidx(q_idx), d_wp(w_proj), d_scores(static_cast<size_t>(n_blocks));
  hipLaunchKernelGGL(Glm5NextDsaScoreBlocksKernel, dim3(n_blocks), dim3(256), 0, nullptr,
                     d_qidx.ptr, d_wp.ptr, d_pool.ptr, n_blocks, idx_h, idx_d, d_scores.ptr);
  HIP_CHECK(hipDeviceSynchronize());
  CheckParity("DSA Lightning Indexer block scores", MaxAbsDiff(cpu_scores, d_scores.ToHost()), 1e-5f);

  // 4. Phase 2B (H1 + M3): O(N) multi-CU radix DSA top-K selection bit-exact parity across all edge cases & 256K scale!
  DevBuf<Glm5NextDsaRadixScratch> d_rad(1);
  HIP_CHECK(hipMemset(d_rad.ptr, 0, sizeof(Glm5NextDsaRadixScratch)));
  for (bool tail_on : {true, false}) {
    const int topk = 8;
    const auto cpu_sel =
        DsaIndexerSelectTopK(q_idx.data(), w_proj.data(), cpu_pool.data(), idx_h, idx_d, L - 1, kpool, topk, tail_on);
    DevBuf<int> d_sel_out(static_cast<size_t>(L));
    DevBuf<int> d_nsel(1);
    LaunchGlm5NextDsaTopKSelectImpl(d_scores.ptr, L, kpool, topk, tail_on, d_rad.ptr, d_sel_out.ptr, d_nsel.ptr,
                                    nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const int gpu_n = d_nsel.ToHost()[0];
    const auto gpu_sel = d_sel_out.ToHost();
    int mismatches = (gpu_n == int(cpu_sel.size())) ? 0 : 1000;
    for (size_t i = 0; i < cpu_sel.size() && int(i) < gpu_n; ++i) {
      if (gpu_sel[i] != cpu_sel[i]) ++mismatches;
    }
    CheckParity(tail_on ? "DSA Radix TopK (always_select_tail=true)" : "DSA Radix TopK (always_select_tail=false)",
                float(mismatches), 0.0f);
  }

  // Case B: a non-aligned budget admits one whole pool; the last complete pool competes.
  {
    const std::vector<float> sc = {10.0f, 5.0f, 3.0f, 1.0f};
    const std::vector<int> expect = {0, 1, 2, 3};
    DevBuf<float> d_sc(sc);
    DevBuf<int> d_sel_out(16), d_nsel(1);
    LaunchGlm5NextDsaTopKSelectImpl(d_sc.ptr, 16, 4, 5, true, d_rad.ptr, d_sel_out.ptr, d_nsel.ptr, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const int gn = d_nsel.ToHost()[0];
    const auto gs = d_sel_out.ToHost();
    int mm = (gn == int(expect.size())) ? 0 : 1000;
    for (size_t i = 0; i < expect.size() && int(i) < gn; ++i) {
      if (gs[i] != expect[i]) ++mm;
    }
    CheckParity("DSA Radix TopK (topk=5, kpool=4, tail=true -> [0,1,2,3])", float(mm), 0.0f);
  }

  // Case C: an unfinished pool cannot compete, even when it has the highest score.
  {
    const std::vector<float> sc = {1.0f, 8.0f, 2.0f, 3.0f, 10.0f};
    const std::vector<int> expect = {4, 5, 6, 7};
    DevBuf<float> d_sc(sc);
    DevBuf<int> d_sel_out(17), d_nsel(1);
    LaunchGlm5NextDsaTopKSelectImpl(d_sc.ptr, 17, 4, 5, false, d_rad.ptr, d_sel_out.ptr, d_nsel.ptr, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const int gn = d_nsel.ToHost()[0];
    const auto gs = d_sel_out.ToHost();
    int mm = (gn == int(expect.size())) ? 0 : 1000;
    for (size_t i = 0; i < expect.size() && int(i) < gn; ++i) {
      if (gs[i] != expect[i]) ++mm;
    }
    CheckParity("DSA Radix TopK (seq=17, topk=5, partial tail, tail=false)", float(mm), 0.0f);
  }

  // Case D: all 256 blocks tie, including the last complete block.
  {
    const std::vector<float> sc(256, 0.0f);
    DevBuf<float> d_sc(sc);
    DevBuf<int> d_sel_out(1024), d_nsel(1);
    LaunchGlm5NextDsaTopKSelectImpl(d_sc.ptr, 1024, 4, 64, true, d_rad.ptr, d_sel_out.ptr, d_nsel.ptr, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const int gn = d_nsel.ToHost()[0];
    const auto gs = d_sel_out.ToHost();
    int mm = (gn == 64) ? 0 : 1000;
    for (int i = 0; i < 64 && i < gn; ++i) {
      if (gs[static_cast<size_t>(i)] != i) ++mm;
    }
    CheckParity("DSA Radix TopK (256 all-tied blocks)", float(mm), 0.0f);
  }

  // Case E (256K scale): n_blocks=65536, seq_len=262144, kpool=4, index_topk=2048, always_select_tail=true!
  {
    const int n_blk = 65536;
    const int seq256k = n_blk * 4;
    const int topk256k = 2048;
    std::vector<float> sc(static_cast<size_t>(n_blk));
    for (int b = 0; b < n_blk; ++b) {
      // Deterministic mix of negative, -0.0f, +0.0f, positive, and intentional ties at the threshold!
      const int bucket = (static_cast<unsigned>(b) * 1103515245u + 12345u) & 0x1FFFu;
      sc[static_cast<size_t>(b)] = (bucket == 4096) ? -0.0f : (static_cast<float>(bucket - 4096) * 0.01f);
    }
    const auto cpu_256k = glm5next_test::DsaOracle(sc.data(), seq256k, 4, topk256k, true);

    DevBuf<float> d_sc(sc);
    DevBuf<int> d_sel_out(static_cast<size_t>(topk256k)), d_nsel(1);
    LaunchGlm5NextDsaTopKSelectImpl(d_sc.ptr, seq256k, 4, topk256k, true, d_rad.ptr, d_sel_out.ptr, d_nsel.ptr,
                                    nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const int gn = d_nsel.ToHost()[0];
    const auto gs = d_sel_out.ToHost();
    int mm = (gn == topk256k) ? 0 : 10000;
    for (int i = 0; i < topk256k && i < gn; ++i) {
      if (gs[static_cast<size_t>(i)] != cpu_256k[static_cast<size_t>(i)]) ++mm;
    }
    CheckParity("DSA Radix TopK (256K scale: 65536 blocks -> 2048 tokens)", float(mm), 0.0f);
  }
}

void TestMoeAndMtpParity(std::mt19937& rng) {
  // Full 288-expert top-8 GLM-5.3-Flash router parity!
  const int E = 288;
  const int K = 8;
  const auto logits = RandVec(rng, static_cast<size_t>(E), -3.0f, 3.0f);
  const auto cbias = RandVec(rng, static_cast<size_t>(E), -0.4f, 0.4f);
  const MoeRouteResult cpu_r = RouteMoeSigmoidNoAuxTc(logits.data(), cbias.data(), E, K, 1, 1, true, 2.5f);

  DevBuf<float> d_logits(logits), d_cbias(cbias), d_rw(static_cast<size_t>(K));
  DevBuf<int> d_rids(static_cast<size_t>(K));
  hipLaunchKernelGGL(Glm5NextMoeRouterNoAuxTcKernel, dim3(1), dim3(256), 0, nullptr,
                     d_logits.ptr, d_cbias.ptr, 1, E, K, 1, 1, 1, 2.5f, d_rids.ptr, d_rw.ptr);
  HIP_CHECK(hipDeviceSynchronize());
  const auto gpu_ids = d_rids.ToHost();
  int id_diff = 0;
  for (int i = 0; i < K; ++i) {
    if (gpu_ids[static_cast<size_t>(i)] != cpu_r.expert_ids[static_cast<size_t>(i)]) ++id_diff;
  }
  CheckParity("MoE 288->8 router ID mismatches", float(id_diff), 0.0f);
  CheckParity("MoE 288->8 router weights", MaxAbsDiff(cpu_r.expert_weights, d_rw.ToHost()), 1e-6f);

  // Regression (HIGH-5): malformed router preconditions must early-return without touching outputs or trapping.
  {
    DevBuf<int> d_sentinel_ids(std::vector<int>(static_cast<size_t>(K), -99));
    DevBuf<float> d_sentinel_w(std::vector<float>(static_cast<size_t>(K), -99.0f));
    // n_group > n_experts, non-divisible n_experts % n_group, and top_k > per_group * topk_group.
    hipLaunchKernelGGL(Glm5NextMoeRouterNoAuxTcKernel, dim3(1), dim3(256), 0, nullptr,
                       d_logits.ptr, d_cbias.ptr, 1, 4, 2, 8, 1, 1, 2.5f, d_sentinel_ids.ptr, d_sentinel_w.ptr);
    hipLaunchKernelGGL(Glm5NextMoeRouterNoAuxTcKernel, dim3(1), dim3(256), 0, nullptr,
                       d_logits.ptr, d_cbias.ptr, 1, 7, 2, 2, 1, 1, 2.5f, d_sentinel_ids.ptr, d_sentinel_w.ptr);
    hipLaunchKernelGGL(Glm5NextMoeRouterNoAuxTcKernel, dim3(1), dim3(256), 0, nullptr,
                       d_logits.ptr, d_cbias.ptr, 1, 8, 5, 4, 2, 1, 2.5f, d_sentinel_ids.ptr, d_sentinel_w.ptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto got_ids = d_sentinel_ids.ToHost();
    int touched = 0;
    for (int v : got_ids) {
      if (v != -99) ++touched;
    }
    CheckParity("MoE invalid-precondition guard", float(touched), 0.0f);
  }

  // Tiny sparse MoE + ungated shared expert + clamped SwiGLU + MTP layer-45 fusion parity.
  const int H = 32;
  const int I = 24;
  const int ne = 8;
  const int tk = 2;
  const auto x = RandVec(rng, static_cast<size_t>(H));
  const auto rw = RandVec(rng, static_cast<size_t>(ne * H));
  const auto rb = RandVec(rng, static_cast<size_t>(ne), -0.2f, 0.2f);
  const auto eg = RandVec(rng, static_cast<size_t>(ne * I * H));
  const auto eu = RandVec(rng, static_cast<size_t>(ne * I * H));
  const auto ed = RandVec(rng, static_cast<size_t>(ne * H * I));
  const auto sg = RandVec(rng, static_cast<size_t>(I * H));
  const auto su = RandVec(rng, static_cast<size_t>(I * H));
  const auto sd = RandVec(rng, static_cast<size_t>(H * I));

  SparseMoeWeightsRef w{rw.data(), rb.data(), eg.data(), eu.data(), ed.data(), sg.data(), su.data(), sd.data()};
  std::vector<float> cpu_moe(static_cast<size_t>(H));
  SparseMoeForward(x.data(), w, H, I, ne, tk, 1, 1, true, 2.5f, 10.0f, cpu_moe.data());

  DevBuf<float> d_x(x), d_rwt(rw), d_rbt(rb), d_rlog(static_cast<size_t>(ne)), d_tw(static_cast<size_t>(tk));
  DevBuf<int> d_tids(static_cast<size_t>(tk));
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((ne + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_rwt.ptr, nullptr, d_x.ptr, 1, ne, H, d_rlog.ptr);
  hipLaunchKernelGGL(Glm5NextMoeRouterNoAuxTcKernel, dim3(1), dim3(256), 0, nullptr,
                     d_rlog.ptr, d_rbt.ptr, 1, ne, tk, 1, 1, 1, 2.5f, d_tids.ptr, d_tw.ptr);
  HIP_CHECK(hipDeviceSynchronize());
  const auto picked = d_tids.ToHost();

  DevBuf<float> d_eg(eg), d_eu(eu), d_ed(ed), d_sg(sg), d_su(su), d_sd(sd);
  DevBuf<float> d_g(static_cast<size_t>(I)), d_u(static_cast<size_t>(I)), d_mid(static_cast<size_t>(I));
  DevBuf<float> d_rout(static_cast<size_t>(tk * H)), d_sout(static_cast<size_t>(H)), d_moe(static_cast<size_t>(H));
  for (int k = 0; k < tk; ++k) {
    const size_t eoff = size_t(picked[static_cast<size_t>(k)]) * static_cast<size_t>(I * H);
    hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((I + 7) / 8, 1), dim3(256), 0, nullptr,
                       d_eg.ptr + eoff, nullptr, d_x.ptr, 1, I, H, d_g.ptr);
    hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((I + 7) / 8, 1), dim3(256), 0, nullptr,
                       d_eu.ptr + eoff, nullptr, d_x.ptr, 1, I, H, d_u.ptr);
    hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3((I + 255) / 256), dim3(256), 0, nullptr,
                       d_g.ptr, d_u.ptr, static_cast<size_t>(I), 10.0f, d_mid.ptr);
    hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((H + 7) / 8, 1), dim3(256), 0, nullptr,
                       d_ed.ptr + eoff, nullptr, d_mid.ptr, 1, H, I, d_rout.ptr + static_cast<size_t>(k * H));
  }
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((I + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_sg.ptr, nullptr, d_x.ptr, 1, I, H, d_g.ptr);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((I + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_su.ptr, nullptr, d_x.ptr, 1, I, H, d_u.ptr);
  hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3((I + 255) / 256), dim3(256), 0, nullptr,
                     d_g.ptr, d_u.ptr, static_cast<size_t>(I), 10.0f, d_mid.ptr);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((H + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_sd.ptr, nullptr, d_mid.ptr, 1, H, I, d_sout.ptr);
  hipLaunchKernelGGL(Glm5NextMoeCombineKernel, dim3(1), dim3(256), 0, nullptr,
                     d_rout.ptr, d_tw.ptr, d_sout.ptr, 1, tk, H, d_moe.ptr);
  HIP_CHECK(hipDeviceSynchronize());
  CheckParity("Sparse MoE + ungated shared expert", MaxAbsDiff(cpu_moe, d_moe.ToHost()), 1e-5f);

  // MTP layer-45 full block parity (enorm/hnorm concat -> eh_proj -> ffn_norm -> SwiGLU -> shared_head norm -> lm_head).
  const int V = 64;
  const auto h_prev = RandVec(rng, static_cast<size_t>(H));
  const auto e_next = RandVec(rng, static_cast<size_t>(H));
  const auto hnorm = RandVec(rng, static_cast<size_t>(H), 0.5f, 1.5f);
  const auto enorm = RandVec(rng, static_cast<size_t>(H), 0.5f, 1.5f);
  const auto eh_proj = RandVec(rng, static_cast<size_t>(H * 2 * H), -0.15f, 0.15f);
  const auto ffn_norm = RandVec(rng, static_cast<size_t>(H), 0.7f, 1.3f);
  const auto fin_norm = RandVec(rng, static_cast<size_t>(H), 0.7f, 1.3f);
  const auto lm_head = RandVec(rng, static_cast<size_t>(V * H), -0.15f, 0.15f);
  MtpBlockWeightsRef mw{enorm.data(), hnorm.data(), eh_proj.data(), ffn_norm.data(), sg.data(),
                        su.data(),    sd.data(),    fin_norm.data(), lm_head.data()};
  std::vector<float> cpu_mtp_h(static_cast<size_t>(H)), cpu_mtp_logits(static_cast<size_t>(V));
  MtpBlockForward(e_next.data(), h_prev.data(), mw, H, I, V, 1e-5f, 10.0f, cpu_mtp_h.data(), cpu_mtp_logits.data());

  DevBuf<float> d_hp(h_prev), d_en(e_next), d_hn(hnorm), d_enn(enorm), d_eh(eh_proj);
  DevBuf<float> d_ffn_n(ffn_norm), d_fin_n(fin_norm), d_lm(lm_head);
  DevBuf<float> d_cat(static_cast<size_t>(2 * H)), d_fused(static_cast<size_t>(H)), d_mnorm(static_cast<size_t>(H));
  DevBuf<float> d_mmlp(static_cast<size_t>(H)), d_mlog(static_cast<size_t>(V));
  hipLaunchKernelGGL(Glm5NextMtpConcatNormKernel, dim3(1), dim3(256), 0, nullptr,
                     d_en.ptr, d_enn.ptr, d_hp.ptr, d_hn.ptr, 1, H, 1e-5f, d_cat.ptr);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((H + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_eh.ptr, nullptr, d_cat.ptr, 1, H, 2 * H, d_fused.ptr);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, nullptr,
                     d_fused.ptr, d_ffn_n.ptr, 1, H, 1e-5f, d_mnorm.ptr);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((I + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_sg.ptr, nullptr, d_mnorm.ptr, 1, I, H, d_g.ptr);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((I + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_su.ptr, nullptr, d_mnorm.ptr, 1, I, H, d_u.ptr);
  hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3((I + 255) / 256), dim3(256), 0, nullptr,
                     d_g.ptr, d_u.ptr, static_cast<size_t>(I), 10.0f, d_mid.ptr);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((H + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_sd.ptr, nullptr, d_mid.ptr, 1, H, I, d_mmlp.ptr);
  hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3((H + 255) / 256), dim3(256), 0, nullptr,
                     d_fused.ptr, d_mmlp.ptr, static_cast<size_t>(H));
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, nullptr,
                     d_fused.ptr, d_fin_n.ptr, 1, H, 1e-5f, d_mnorm.ptr);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((V + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_lm.ptr, nullptr, d_mnorm.ptr, 1, V, H, d_mlog.ptr);
  HIP_CHECK(hipDeviceSynchronize());
  CheckParity("MTP Layer-45 hidden", MaxAbsDiff(cpu_mtp_h, d_fused.ToHost()), 1e-5f);
  CheckParity("MTP Layer-45 logits", MaxAbsDiff(cpu_mtp_logits, d_mlog.ToHost()), 1e-5f);
}

struct VisionErrors {
  double abs_max = 0, rel_max = 0;
  double dot = 0, ref2 = 0, got2 = 0;

  void Compare(double ref, double got) {
    if (!std::isfinite(ref) || !std::isfinite(got)) throw std::runtime_error("nonfinite vision output");
    const double err = std::abs(ref - got);
    abs_max = std::max(abs_max, err);
    // Near zero, use an absolute tolerance instead of dividing by cancellation noise.
    rel_max = std::max(rel_max, err / std::max(0.01, std::abs(ref)));
    dot += ref * got;
    ref2 += ref * ref;
    got2 += got * got;
  }

  void Check(const char* what, int rows, int dim, bool fp32) const {
    const double cosine = dot / std::sqrt(ref2 * got2);
    std::printf("  vision %s N=%d dim=%d abs=%.5g rel=%.5g cos=%.12f\n", what, rows, dim, abs_max, rel_max, cosine);
    if (!(abs_max < (fp32 ? 2e-5 : 1.5e-3) && rel_max < (fp32 ? 0.001 : 0.08) &&
          cosine > (fp32 ? 0.99999999 : 0.999995))) {
      throw std::runtime_error("vision parity failed");
    }
  }
};

void TestVisionAttentionGrids() {
  std::mt19937 rng(14819);
  constexpr int heads = 2;
  struct Grid { int height, width, dim; };
  for (auto [height, width, dim] : {Grid{2, 2, 4}, {6, 10, 12}, {6, 14, 60}, {10, 14, 128},
                                   {2, 2, 64}, {6, 6, 64}, {10, 26, 64}, {32, 32, 64},
                                   {110, 110, 64}, {128, 128, 64}}) {
    const int n = height * width;
    const size_t count = size_t(n) * heads * dim;
    const auto q = RandVec(rng, count, -1.5f, 1.5f);
    auto k = RandVec(rng, count, -1.5f, 1.5f);
    const auto v = RandVec(rng, count, -1.0f, 1.0f);
    // The first query must see the last key, even across a partial K/V tile.
    for (int d = 0; d < dim; ++d) k[(n - 1) * heads * dim + d] = 4.f * q[d];
    DevBuf<float> dq(q), dk(k), dv(v), pack(3 * count), out(count);
    HIP_CHECK(hipMemset(out.ptr, 0xff, count * sizeof(float)));
    LaunchGlm5NextVisionAttention(dq.ptr, dk.ptr, dv.ptr, n, heads, dim, pack.ptr, out.ptr, nullptr);
    HIP_CHECK(hipGetLastError());
    const auto got = out.ToHost();
    for (float f : got) if (!std::isfinite(f)) throw std::runtime_error("missing vision output");
    std::vector<float> ref(count);
    std::vector<double> scores(n);
    VisionErrors errors;
    for (int t = 0; t < n; ++t) {
      if (n > 1024 && t != 0 && t != 15 && t != 16 && t != 63 && t != 64 && t != n / 2 && t < n - 4) continue;
      for (int h = 0; h < heads; ++h) {
        VisionAttentionRow(q.data(), k.data(), v.data(), n, heads, dim, t, h, scores.data(), ref.data());
        for (int i = (t * heads + h) * dim; i < (t * heads + h + 1) * dim; ++i) errors.Compare(ref[i], got[i]);
      }
    }
    errors.Check("attention", n, dim, crucible::NumericsExact() || dim != 64);
  }
}

void TestVisionSmallProbabilities(int dim, bool tail_values) {
  constexpr int n = 16384;
  // A 17-point gap tests the sum of many small weights. At 17.5 an unscaled
  // half probability rounds to zero and can erase the whole output.
  const float key = tail_values ? 1.09375f : 1.0625f;
  std::vector<float> q(n * dim, dim == 16 ? 2.f : 1.f), k(n * dim, -key), v(n * dim, tail_values ? 4.f : 0.f);
  std::fill_n(k.begin(), dim, key);
  std::fill_n(v.begin(), dim, tail_values ? 0.f : 1.f);
  // A constant channel checks the running numerator independently of the denominator.
  for (int i = 0; i < n; ++i) v[i * dim + 1] = 1.f;
  DevBuf<float> dq(q), dk(k), dv(v), pack(v.size() * 3), out(v.size());
  LaunchGlm5NextVisionAttention(dq.ptr, dk.ptr, dv.ptr, n, 1, dim, pack.ptr, out.ptr, nullptr);
  const auto got = out.ToHost();
  std::vector<float> ref(dim);
  std::vector<double> scores(n);
  VisionAttentionRow(q.data(), k.data(), v.data(), n, 1, dim, 0, 0, scores.data(), ref.data());
  VisionErrors errors;
  for (size_t i = 0; i < got.size(); ++i) errors.Compare(ref[i % dim], got[i]);
  errors.Check("small tail", n, dim, crucible::NumericsExact() || dim != 64);
}

void TestVisionDownsampleCancellation() {
  constexpr int rows = 16, width = 4096, cols = 128;
  std::vector<float> x(rows * width), w(cols * width);
  for (int i = 0; i < rows * width; ++i) x[i] = 1.f + (i % width < width / 2 ? 0x1p-14f : -0x1p-14f);
  for (int i = 0; i < cols * width; ++i) w[i] = i % width < width / 2 ? 1.f / 32 : -1.f / 32;
  DevBuf<float> dx(x), dw(w), dst(rows * cols);
  LaunchGlm5NextVisionDense(dw.ptr, nullptr, dx.ptr, rows, cols, width, dst.ptr, nullptr);
  std::vector<float> ref(cols);
  MatVec(w.data(), x.data(), cols, width, ref.data());
  VisionErrors errors;
  for (float f : dst.ToHost()) errors.Compare(ref[0], f);
  errors.Check("downsample cancellation", rows, width, true);

  // Alternating merger rows amplify the same residual through post-projection norm.
  for (int o = 1; o < cols; o += 2) {
    for (int i = 0; i < width; ++i) w[o * width + i] = -w[o * width + i];
  }
  DevBuf<float> merger(w), normalized(rows * cols);
  LaunchGlm5NextVisionDense(merger.ptr, nullptr, dx.ptr, rows, cols, width, dst.ptr, nullptr);
  Glm5NextLayerNormKernel<<<rows, 256>>>(dst.ptr, nullptr, nullptr, rows, cols, 1e-5f, normalized.ptr);
  MatVec(w.data(), x.data(), cols, width, ref.data());
  LayerNorm(ref.data(), nullptr, nullptr, cols, 1e-5f, ref.data());
  const auto actual = normalized.ToHost();
  VisionErrors norm_errors;
  for (int i = 0; i < rows * cols; ++i) norm_errors.Compare(ref[i % cols], actual[i]);
  norm_errors.Check("merger cancellation", rows, width, true);
}

void TestVisionDenseProjection() {
  std::mt19937 rng(132);
  constexpr int rows = 259, in = 256, out = 384;
  const auto x = RandVec(rng, rows * in), w = RandVec(rng, out * in, -0.1f, 0.1f), bias = RandVec(rng, out);
  DevBuf<float> dx(x), dw(w), db(bias), dst(rows * out), packed((rows + out) * in / 2);
  for (bool biased : {false, true}) {
    HIP_CHECK(hipMemset(dst.ptr, 0xff, rows * out * sizeof(float)));
    LaunchGlm5NextVisionDense(dw.ptr, biased ? db.ptr : nullptr, dx.ptr, rows, out, in, dst.ptr, nullptr,
                              packed.ptr, packed.count * sizeof(float));
    HIP_CHECK(hipGetLastError());
    const auto got = dst.ToHost();
    std::vector<float> ref(out);
    VisionErrors errors;
    for (int t = 0; t < rows; ++t) {
      MatVecBias(w.data(), biased ? bias.data() : nullptr, x.data() + t * in, out, in, ref.data());
      for (int d = 0; d < out; ++d) errors.Compare(ref[d], got[t * out + d]);
    }
    errors.Check("dense", rows, out, crucible::NumericsExact());
  }
}

void TestVisionTowerEndToEndParity(std::mt19937& rng, bool tiled = false, bool split = false) {
  auto vg = kGlm5NextVisionTiny;
  if (tiled) {
    vg.image_size = 448;
    vg.patch_size = 14;
    vg.hidden_size = 128;
    vg.intermediate_size = 256;
    vg.out_hidden_size = 128;
    vg.projection_intermediate_size = 256;
  }
  const int grid_h = tiled ? 2 : 4;
  const int grid_w = tiled ? 34 : 4;
  const int H = vg.hidden_size;
  const int I = vg.intermediate_size;
  const int D_out = vg.out_hidden_size;
  const int P_inter = vg.projection_intermediate_size;
  const int patch_dim = vg.in_channels * vg.temporal_patch_size * vg.patch_size * vg.patch_size;
  const int merged_w = vg.MergedWidth();

  const auto pixels = RandVec(rng, size_t(vg.in_channels * vg.temporal_patch_size * (grid_h * vg.patch_size) *
                                          (grid_w * vg.patch_size)));
  const auto pe_w = RandVec(rng, static_cast<size_t>(H * patch_dim), -0.1f, 0.1f);
  const auto pe_b = RandVec(rng, static_cast<size_t>(H), -0.1f, 0.1f);
  const auto post_ln = RandVec(rng, static_cast<size_t>(H), 0.7f, 1.3f);
  const auto ds_w = RandVec(rng, static_cast<size_t>(D_out * merged_w), -0.1f, 0.1f);
  const auto ds_b = RandVec(rng, static_cast<size_t>(D_out), -0.1f, 0.1f);
  const auto mp_w = RandVec(rng, static_cast<size_t>(D_out * D_out), -0.1f, 0.1f);
  const auto mpn_w = RandVec(rng, static_cast<size_t>(D_out), 0.7f, 1.3f);
  const auto mpn_b = RandVec(rng, static_cast<size_t>(D_out), -0.1f, 0.1f);
  const auto mg_w = RandVec(rng, static_cast<size_t>(P_inter * D_out), -0.1f, 0.1f);
  const auto mu_w = RandVec(rng, static_cast<size_t>(P_inter * D_out), -0.1f, 0.1f);
  const auto md_w = RandVec(rng, static_cast<size_t>(D_out * P_inter), -0.1f, 0.1f);

  struct BlkStore {
    std::vector<float> n1, qkv_w, qkv_b, qn, kn, pw, pb, n2, gw, gb, uw, ub, dw, db;
  };
  std::vector<BlkStore> blks(static_cast<size_t>(vg.depth));
  VisionTowerWeightsRef ref;
  ref.patch_embed_w = pe_w.data();
  ref.patch_embed_b = pe_b.data();
  ref.post_layernorm = post_ln.data();
  ref.downsample_w = ds_w.data();
  ref.downsample_b = ds_b.data();
  ref.merger_proj_w = mp_w.data();
  ref.merger_post_norm_w = mpn_w.data();
  ref.merger_post_norm_b = mpn_b.data();
  ref.merger_gate_w = mg_w.data();
  ref.merger_up_w = mu_w.data();
  ref.merger_down_w = md_w.data();

  for (int l = 0; l < vg.depth; ++l) {
    auto& b = blks[static_cast<size_t>(l)];
    b.n1 = RandVec(rng, static_cast<size_t>(H), 0.7f, 1.3f);
    b.qkv_w = RandVec(rng, static_cast<size_t>(3 * H * H), -0.15f, 0.15f);
    b.qkv_b = RandVec(rng, static_cast<size_t>(3 * H), -0.1f, 0.1f);
    b.qn = RandVec(rng, size_t(vg.HeadDim()), 0.7f, 1.3f);
    b.kn = RandVec(rng, size_t(vg.HeadDim()), 0.7f, 1.3f);
    b.pw = RandVec(rng, static_cast<size_t>(H * H), -0.15f, 0.15f);
    b.pb = RandVec(rng, static_cast<size_t>(H), -0.1f, 0.1f);
    b.n2 = RandVec(rng, static_cast<size_t>(H), 0.7f, 1.3f);
    b.gw = RandVec(rng, static_cast<size_t>(I * H), -0.15f, 0.15f);
    b.gb = RandVec(rng, static_cast<size_t>(I), -0.1f, 0.1f);
    b.uw = RandVec(rng, static_cast<size_t>(I * H), -0.15f, 0.15f);
    b.ub = RandVec(rng, static_cast<size_t>(I), -0.1f, 0.1f);
    b.dw = RandVec(rng, static_cast<size_t>(H * I), -0.15f, 0.15f);
    b.db = RandVec(rng, static_cast<size_t>(H), -0.1f, 0.1f);
    ref.blocks.push_back({b.n1.data(), b.qkv_w.data(), b.qkv_b.data(), b.qn.data(), b.kn.data(), b.pw.data(),
                          b.pb.data(), b.n2.data(), b.gw.data(), b.gb.data(), b.uw.data(), b.ub.data(), b.dw.data(),
                          b.db.data()});
  }

  const auto cpu_vis = VisionTowerForward(vg, ref, pixels.data(), grid_h, grid_w);

  // Use the production encoder so this test also checks the scratch lifetimes.
  Glm5NextDeviceWeights weights;
  weights.cfg.vision = vg;
  weights.cfg.has_vision = true;
  auto& vision = weights.vision;
  vision.loaded = true;
  auto& arena = weights.arena2_small_embed;
  arena = Glm5NextDeviceArena(4 << 20);
  auto dense = [&](int in, int out, const std::vector<float>& w, const std::vector<float>& bias = {}) {
    return Glm5NextLinearRef{.in_dim = in, .out_dim = out, .dense_w = arena.UploadVector(w),
                             .bias = arena.UploadVector(bias)};
  };
  vision.patch_embed_w = arena.UploadVector(pe_w);
  vision.patch_embed_b = arena.UploadVector(pe_b);
  for (const auto& b : blks) {
    auto& block = vision.blocks.emplace_back();
    block.norm1 = arena.UploadVector(b.n1);
    block.norm2 = arena.UploadVector(b.n2);
    block.q_norm = arena.UploadVector(b.qn);
    block.k_norm = arena.UploadVector(b.kn);
    block.split_qkv = split;
    if (split) {
      auto slice = [&](int i) {
        return dense(H, H, {b.qkv_w.begin() + i * H * H, b.qkv_w.begin() + (i + 1) * H * H},
                     {b.qkv_b.begin() + i * H, b.qkv_b.begin() + (i + 1) * H});
      };
      block.q_proj = slice(0);
      block.k_proj = slice(1);
      block.v_proj = slice(2);
    } else {
      block.qkv_fused = dense(H, 3 * H, b.qkv_w, b.qkv_b);
    }
    block.proj = dense(H, H, b.pw, b.pb);
    block.mlp_gate = dense(H, I, b.gw, b.gb);
    block.mlp_up = dense(H, I, b.uw, b.ub);
    block.mlp_down = dense(I, H, b.dw, b.db);
  }
  vision.post_layernorm = arena.UploadVector(post_ln);
  vision.downsample_out_dim = D_out;
  vision.downsample_w = arena.UploadVector(ds_w);
  vision.downsample_b = arena.UploadVector(ds_b);
  vision.merger_proj = dense(D_out, D_out, mp_w);
  vision.merger_post_norm_w = arena.UploadVector(mpn_w);
  vision.merger_post_norm_b = arena.UploadVector(mpn_b);
  vision.merger_gate = dense(D_out, P_inter, mg_w);
  vision.merger_up = dense(D_out, P_inter, mu_w);
  vision.merger_down = dense(P_inter, D_out, md_w);
  Glm5NextDeviceWorkspace ws;
  const auto actual = Glm5NextEncodeVisionGpu(weights, pixels.data(), grid_h, grid_w, ws);
  CheckParity("Vision Tower end-to-end (ViT+merge)", MaxAbsDiff(cpu_vis, actual),
              tiled && !crucible::NumericsExact() ? 0.003f : 1e-4f);
  VisionErrors errors;
  for (size_t i = 0; i < actual.size(); ++i) errors.Compare(cpu_vis[i], actual[i]);
  errors.Check("tower", grid_h * grid_w, vg.HeadDim(), crucible::NumericsExact());
  bool refused = false;
  try {
    (void)Glm5NextEncodeVisionGpu(weights, pixels.data(), 65536, 65536, ws);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  if (!refused) throw std::runtime_error("encoder accepted an overflowing patch grid");
}

// Tiny end-to-end text trunk chain: 4-stream mHC -> input_layernorm -> KDA -> mHC update ->
// post_attn_layernorm -> Dense SwiGLU -> mHC update -> MLA/DSA -> Sparse MoE -> final RMSNorm -> MTP Layer 45.
void TestTextAndMtpEndToEndChain(std::mt19937& rng) {
  const int m = 4;
  const int H = 32;
  const int I = 48;
  const int out_d = 2 * m + m * m;

  const auto embed0 = RandVec(rng, static_cast<size_t>(H));
  const auto embed1 = RandVec(rng, static_cast<size_t>(H));
  // Broadcast initial hidden vector across 4 mHC streams.
  std::vector<float> streams(static_cast<size_t>(m * H));
  for (int s = 0; s < m; ++s) std::copy(embed0.begin(), embed0.end(), streams.begin() + s * H);

  const auto hc_fn = RandVec(rng, static_cast<size_t>(out_d * m * H), -0.15f, 0.15f);
  const std::vector<float> hc_scale = {0.5f, 0.5f, 1.0f};
  const auto hc_base = RandVec(rng, static_cast<size_t>(out_d), -0.5f, 0.5f);
  const auto ln1 = RandVec(rng, static_cast<size_t>(H), 0.8f, 1.2f);
  const auto w_gate = RandVec(rng, static_cast<size_t>(I * H), -0.15f, 0.15f);
  const auto w_up = RandVec(rng, static_cast<size_t>(I * H), -0.15f, 0.15f);
  const auto w_down = RandVec(rng, static_cast<size_t>(H * I), -0.15f, 0.15f);
  const auto final_ln = RandVec(rng, static_cast<size_t>(H), 0.8f, 1.2f);
  const auto mtp_hn = RandVec(rng, static_cast<size_t>(H), 0.8f, 1.2f);
  const auto mtp_en = RandVec(rng, static_cast<size_t>(H), 0.8f, 1.2f);
  const auto mtp_eh = RandVec(rng, static_cast<size_t>(H * 2 * H), -0.15f, 0.15f);

  // CPU reference chain.
  const MhcCoeffs c = MhcComputeDynamicCoeffs(streams.data(), m, H, hc_fn.data(), hc_scale.data(), hc_base.data(),
                                              20, 1e-6f, 1e-5f);
  std::vector<float> pre(static_cast<size_t>(H)), n1(static_cast<size_t>(H)), mlp_out(static_cast<size_t>(H)), streams2(static_cast<size_t>(m * H));
  MhcPreMix(streams.data(), c.h_pre.data(), m, H, pre.data());
  RmsNorm(pre.data(), ln1.data(), H, 1e-5f, n1.data());
  DenseSwiGluMlp(n1.data(), w_gate.data(), w_up.data(), w_down.data(), H, I, 10.0f, mlp_out.data());
  MhcPostResUpdate(streams.data(), mlp_out.data(), c.h_res.data(), c.h_post.data(), m, H, streams2.data());
  std::vector<float> collapse_w(static_cast<size_t>(m), 0.25f), collapsed(static_cast<size_t>(H)), cpu_final(static_cast<size_t>(H)), cpu_mtp(static_cast<size_t>(H));
  MhcPreMix(streams2.data(), collapse_w.data(), m, H, collapsed.data());
  RmsNorm(collapsed.data(), final_ln.data(), H, 1e-5f, cpu_final.data());
  std::vector<float> cat_cpu(static_cast<size_t>(2 * H));
  RmsNorm(embed1.data(), mtp_en.data(), H, 1e-5f, cat_cpu.data());
  RmsNorm(cpu_final.data(), mtp_hn.data(), H, 1e-5f, cat_cpu.data() + H);
  MatVec(mtp_eh.data(), cat_cpu.data(), H, 2 * H, cpu_mtp.data());

  // GPU chain.
  DevBuf<float> d_st(streams), d_fn(hc_fn), d_sc(hc_scale), d_base(hc_base);
  DevBuf<float> d_hp(static_cast<size_t>(m)), d_hpo(static_cast<size_t>(m)), d_hr(static_cast<size_t>(m * m));
  DevBuf<float> d_pre(static_cast<size_t>(H)), d_ln1(ln1), d_n1(static_cast<size_t>(H));
  DevBuf<float> d_wg(w_gate), d_wu(w_up), d_wd(w_down), d_g(static_cast<size_t>(I)), d_u(static_cast<size_t>(I)), d_mid(static_cast<size_t>(I)), d_mlp(static_cast<size_t>(H));
  DevBuf<float> d_st2(static_cast<size_t>(m * H)), d_cw(collapse_w), d_col(static_cast<size_t>(H)), d_fln(final_ln), d_fin(static_cast<size_t>(H));
  DevBuf<float> d_e1(embed1), d_mhn(mtp_hn), d_men(mtp_en), d_meh(mtp_eh), d_cat(static_cast<size_t>(2 * H)), d_mtp(static_cast<size_t>(H));

  hipLaunchKernelGGL(Glm5NextMhcDynamicCoeffsKernel, dim3(1), dim3(256), 0, nullptr,
                     d_st.ptr, d_fn.ptr, d_sc.ptr, d_base.ptr, 1, m, H, 20, 1e-6f, 1e-5f, d_hp.ptr, d_hpo.ptr, d_hr.ptr);
  hipLaunchKernelGGL(Glm5NextMhcPreMixKernel, dim3(1), dim3(256), 0, nullptr, d_st.ptr, d_hp.ptr, 1, m, H, d_pre.ptr);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, nullptr, d_pre.ptr, d_ln1.ptr, 1, H, 1e-5f, d_n1.ptr);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((I + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_wg.ptr, nullptr, d_n1.ptr, 1, I, H, d_g.ptr);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((I + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_wu.ptr, nullptr, d_n1.ptr, 1, I, H, d_u.ptr);
  hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3((I + 255) / 256), dim3(256), 0, nullptr,
                     d_g.ptr, d_u.ptr, static_cast<size_t>(I), 10.0f, d_mid.ptr);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((H + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_wd.ptr, nullptr, d_mid.ptr, 1, H, I, d_mlp.ptr);
  hipLaunchKernelGGL(Glm5NextMhcPostResUpdateKernel, dim3(m), dim3(256), 0, nullptr,
                     d_st.ptr, d_mlp.ptr, d_hr.ptr, d_hpo.ptr, 1, m, H, d_st2.ptr);
  hipLaunchKernelGGL(Glm5NextMhcPreMixKernel, dim3(1), dim3(256), 0, nullptr, d_st2.ptr, d_cw.ptr, 1, m, H, d_col.ptr);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, nullptr, d_col.ptr, d_fln.ptr, 1, H, 1e-5f, d_fin.ptr);
  hipLaunchKernelGGL(Glm5NextMtpConcatNormKernel, dim3(1), dim3(256), 0, nullptr,
                     d_e1.ptr, d_men.ptr, d_fin.ptr, d_mhn.ptr, 1, H, 1e-5f, d_cat.ptr);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3((H + 7) / 8, 1), dim3(256), 0, nullptr,
                     d_meh.ptr, nullptr, d_cat.ptr, 1, H, 2 * H, d_mtp.ptr);
  HIP_CHECK(hipDeviceSynchronize());

  CheckParity("Text+mHC+SwiGLU final hidden", MaxAbsDiff(cpu_final, d_fin.ToHost()), 1e-5f);
  CheckParity("Text+mHC+MTP Layer-45 output", MaxAbsDiff(cpu_mtp, d_mtp.ToHost()), 1e-5f);
}

// The graph path takes the position from the device. The batch path takes it from the capture.
// Use different layers so a short range must still leave the next layer at its fixed offset.
void TestVerifyKpoolRollback(Glm5NextConfig cfg) {
  cfg.layer_types = {LayerKind::kMlaDsa, LayerKind::kMlaDsa};
  constexpr int ctx = 32, drafts = 15, rows = drafts + 1;
  const int dim = cfg.geom.index_head_dim, pool = cfg.geom.index_kpool;
  // The two slots have different first blocks and different row counts in the same launch.
  const std::vector<int> starts{4, 11};
  Glm5NextDeviceState states[] = {{cfg, ctx}, {cfg, ctx}};
  Glm5NextKdaRollbackBuffer buffers[] = {Glm5NextKdaRollbackBuffer(cfg, drafts), Glm5NextKdaRollbackBuffer(cfg, drafts)};
  DevBuf<int> d_pos(starts);
  DevBuf<float> keys(std::vector<float>(2 * rows * dim, 0.25f)), gates(std::vector<float>(2 * rows * dim, 0.0f));
  const size_t tail = Align256(buffers[0].tail_bytes), row = Align256(buffers[0].pool_row_bytes);
  const size_t bytes = (ctx / pool) * buffers[0].pool_row_bytes;
  std::vector<uint16_t> initial(bytes / sizeof(uint16_t));
  std::iota(initial.begin(), initial.end(), 0x1100);
  Glm5NextDsaSnapBatchArgs args{};
  for (int b = 0; b < 2; ++b) {
    auto& st = states[b];
    auto& rb = buffers[b];
    st.pos = starts[b];
    st.mtp_warmed_pos = st.pos - 1;
    rb.CaptureMtpOnly(st);
    for (auto& m : st.mla) {
      HIP_CHECK(hipMemcpy(m.idx_tail_k, keys.ptr, rb.tail_bytes, hipMemcpyDeviceToDevice));
      HIP_CHECK(hipMemset(m.idx_tail_gate, 0, rb.tail_bytes));
      HIP_CHECK(hipMemcpy(m.idx_kpool_bf16, initial.data(), bytes, hipMemcpyHostToDevice));
    }
    auto& m = st.mla[0];
    hipLaunchKernelGGL(Glm5NextDsaCompressAndSnapAtPosBf16Kernel, dim3(1), dim3(128), 0, nullptr,
                       d_pos.ptr + b, rows, pool, dim, ctx, keys.ptr, gates.ptr, nullptr, m.idx_tail_k,
                       m.idx_tail_gate, m.idx_kpool_bf16, rb.VerifyMlaBasePtr(0), rb.verify_mla_step_stride,
                       tail, row, drafts);
    args.off[b] = b * rows;
    args.tail_k[b] = st.mla[1].idx_tail_k;
    args.tail_gate[b] = st.mla[1].idx_tail_gate;
    args.kpool_bf16[b] = st.mla[1].idx_kpool_bf16;
    args.snap_mla_base[b] = rb.VerifyMlaBasePtr(1);
    args.tc[b] = rows;
    args.pos0[b] = st.pos;
    args.blocks[b] = rb.saved_mla_blocks;
    args.max_drafts_cap[b] = drafts;
  }
  hipLaunchKernelGGL(Glm5NextDsaCompressAndSnapBatchBf16Kernel, dim3(2), dim3(128), 0, nullptr,
                     args, 2, pool, dim, keys.ptr, gates.ptr, nullptr, buffers[0].verify_mla_step_stride, tail, row);
  HIP_CHECK(hipDeviceSynchronize());

  for (int b = 0; b < 2; ++b) {
    auto& st = states[b];
    auto& rb = buffers[b];
    const int pos = starts[b];
    // Poison both sides too: restore must not write a finalized row or a row past the horizon.
    for (int step : {0, drafts - 1}) {
      for (auto& layer : st.mla) HIP_CHECK(hipMemset(layer.idx_kpool_bf16, 0x55, bytes));
      if (step == 0) rb.RestoreVerifyStep(step, st, nullptr);
      else Glm5NextRestoreVerifyStepGpu(rb, step, st, nullptr);
      std::vector<uint16_t> expected(initial.size(), 0x5555), got(initial.size());
      const int begin = (pos / pool) * dim, end = ((pos + drafts) / pool + 1) * dim;
      std::copy(initial.begin() + begin, initial.begin() + end, expected.begin() + begin);
      // A uniform key compresses to BF16 0.25. Later blocks retain their distinct original values.
      std::fill(expected.begin() + begin, expected.begin() + ((pos + step) / pool + 1) * dim, 0x3e80);
      for (auto& layer : st.mla) {
        HIP_CHECK(hipMemcpy(got.data(), layer.idx_kpool_bf16, bytes, hipMemcpyDeviceToHost));
        CheckParity("C1 verify rollback at full draft depth", got == expected && st.pos == pos + step + 1 ? 0 : 1, 0);
      }
    }
  }
}

void TestPagedKpoolRollback(const Glm5NextConfig& cfg) {
  constexpr int drafts = 15, ctx = 128;
  const int dim = cfg.geom.index_head_dim, pool = cfg.geom.index_kpool;
  Glm5NextUnifiedKvSlab slab(cfg, 2, 1, 2);
  CheckParity("Rollback segment allocation", slab.TryAllocateSegment(0) ? 0 : 1, 0);
  Glm5NextDeviceState st(cfg, ctx, &slab, 0), peer(cfg, ctx, &slab, 1);
  const int32_t pages[] = {0, 1};
  st.BindPages(pages);
  peer.BindPages({pages, 1});
  const auto* mla = slab.host_tables.mla_kpool[0][0];
  const auto* mtp = slab.host_tables.mtp_kpool[0][0];
  CheckParity("Peer aliases both prefix pools",
              peer.ResolveMlaKpoolBlockPtr(1, 0) == mla && peer.ResolveMtpKpoolBlockPtr(0, 0) == mtp + dim ? 0 : 1, 0);
  Glm5NextKdaRollbackBuffer rb(cfg, drafts);
  // This test captures only MLA during verify. Supply the step-zero KDA state separately.
  HIP_CHECK(hipMemset(rb.base + rb.verify_snap_offset, 0, rb.per_kda_bytes));
  const size_t elems = (ctx / pool) * dim;
  auto check = [&](const char* name, const uint16_t* data, int pos, int shift, bool restored) {
    std::vector<uint16_t> expected(elems, 0x5555), got(elems);
    if (restored) {
      for (int t = 0; t <= drafts; ++t) {
        const int block = (pos + t) / pool + shift;
        std::fill_n(expected.begin() + block * dim, dim, 0x1111);
      }
    }
    HIP_CHECK(hipMemcpy(got.data(), data, elems * sizeof(uint16_t), hipMemcpyDeviceToHost));
    CheckParity(name, got == expected ? 0 : 1, 0);
  };
  for (int pos : {64, 65, 68}) {
    st.pos = pos;
    st.mtp_warmed_pos = pos - 1;
    HIP_CHECK(hipMemset(slab.segment_bases[0], 0x11, slab.segment_alloc_bytes));
    rb.Capture(st);
    rb.CaptureVerifyMlaStep(0, 1, st);
    // Simulate a peer changing the prefix between capture and restore. Only page 1 is writable.
    HIP_CHECK(hipMemset(slab.segment_bases[0], 0x55, slab.segment_alloc_bytes));
    rb.Restore(st);
    check("Paged full rollback MLA", mla, pos, 0, true);
    check("Paged full rollback shifted MTP", mtp, pos - 1, 1, true);
    HIP_CHECK(hipMemset(slab.segment_bases[0], 0x55, slab.segment_alloc_bytes));
    st.mtp_warmed_pos += drafts;
    rb.RestoreVerifyStep(0, st, nullptr);
    rb.RestoreMtpIdxAndPrevHidden(st, nullptr);
    CheckParity("Paged rebuild watermark", st.mtp_warmed_pos == pos - 1 && st.pos == pos + 1 ? 0 : 1, 0);
    check("Paged verify rollback MLA", mla, pos, 0, true);
    check("Paged accepted MTP rebuild", mtp, pos - 1, 1, true);
    st.pos = pos;
    HIP_CHECK(hipMemset(slab.segment_bases[0], 0x11, slab.segment_alloc_bytes));
    rb.CaptureMtpOnly(st);
    HIP_CHECK(hipMemset(slab.segment_bases[0], 0x55, slab.segment_alloc_bytes));
    rb.RestoreMtpOnly(st);
    check("Paged draft rollback leaves MLA untouched", mla, pos, 0, false);
    check("Paged draft rollback shifted MTP", mtp, pos - 1, 1, true);
  }
}

void TestSprint4BWmmaPrefillParity(std::mt19937& rng) {
  auto f32_to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(r >> 16);
  };
  auto bf16_to_f32 = [](uint16_t b) -> float {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  auto f32_to_f16 = [](float f) -> __half { return __float2half(f); };

  // 1. Chunkwise WY BF16 WMMA KDA prefill (T=70 = 2 full BT=32 chunks + 6-token tail, nh=4, D=128) vs CPU WY!
  {
    const int T = 70, nh = 4, D = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const auto Q = RandVec(rng, size_t(T * nh * D), -0.3f, 0.3f);
    const auto K = RandVec(rng, size_t(T * nh * D), -0.3f, 0.3f);
    const auto V = RandVec(rng, size_t(T * nh * D), -0.3f, 0.3f);
    const auto LD = RandVec(rng, size_t(T * nh * D), -5.0f, -0.05f);
    const auto Beta = RandVec(rng, size_t(T * nh), 0.05f, 0.6f);
    const auto S0 = RandVec(rng, size_t(nh * D * D), -0.1f, 0.1f);
    std::vector<uint16_t> S0_bf16(S0.size());
    std::vector<float> S_cpu(S0.size());
    for (size_t i = 0; i < S0.size(); ++i) {
      S0_bf16[i] = f32_to_bf16(S0[i]);
      S_cpu[i] = bf16_to_f32(S0_bf16[i]);
    }
    std::vector<float> O_cpu(size_t(T * nh * D), 0.0f);
    for (int h = 0; h < nh; ++h) {
      std::vector<float> qh(size_t(T * D)), kh(size_t(T * D)), vh(size_t(T * D)), ldh(size_t(T * D)),
          bh(static_cast<size_t>(T)), oh(size_t(T * D));
      for (int t = 0; t < T; ++t) {
        const size_t off = (size_t(t) * nh + h) * D;
        std::copy_n(Q.data() + off, D, qh.data() + size_t(t) * D);
        std::copy_n(K.data() + off, D, kh.data() + size_t(t) * D);
        std::copy_n(V.data() + off, D, vh.data() + size_t(t) * D);
        std::copy_n(LD.data() + off, D, ldh.data() + size_t(t) * D);
        bh[size_t(t)] = Beta[size_t(t) * nh + h];
      }
      KdaChunkwiseForward(qh.data(), kh.data(), vh.data(), ldh.data(), bh.data(), T, D, 32, scale,
                          S_cpu.data() + size_t(h) * D * D, oh.data());
      for (int t = 0; t < T; ++t) {
        std::copy_n(oh.data() + size_t(t) * D, D, O_cpu.data() + (size_t(t) * nh + h) * D);
      }
    }

    DevBuf<float> d_q(Q), d_k(K), d_v(V), d_ld(LD), d_b(Beta), d_lg(Q.size()), d_o(O_cpu.size());
    DevBuf<uint16_t> d_s(S0_bf16);
    hipLaunchKernelGGL(Glm5NextKdaPrefillWyWmmaBf16Kernel, dim3(nh), dim3(256), 0, nullptr, d_q.ptr, d_k.ptr, d_v.ptr,
                       d_ld.ptr, d_b.ptr, T, nh, scale, d_lg.ptr, d_s.ptr, d_o.ptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto O_gpu = d_o.ToHost();
    const auto S_gpu_bf16 = d_s.ToHost();
    std::vector<float> S_gpu(S_gpu_bf16.size());
    for (size_t i = 0; i < S_gpu.size(); ++i) S_gpu[i] = bf16_to_f32(S_gpu_bf16[i]);
    // BF16 WMMA has ~1/128 mantissa precision (~5e-3 max error over 70 steps).
    CheckParity("KDA WY BF16 WMMA Prefill out (T=70)", MaxAbsDiff(O_cpu, O_gpu), 1.5e-2f);
    CheckParity("KDA WY BF16 WMMA Prefill state (T=70)", MaxAbsDiff(S_cpu, S_gpu), 1.5e-2f);
  }

  // 2. FlashMLA BF16 WMMA causal + sparse + FP16 WMMA absorb/unabsorb (T=40, nh=16, Dq=64, Dv=64, R=512).
  {
    const int T = 40, nh = 16, Dq = 64, Dv = 64, R = 512, kpool = 4, idx_h = 8, idx_d = 32, topk = 16;
    const auto Q = RandVec(rng, size_t(T * nh * Dq), -0.3f, 0.3f);
    const auto Ckv_raw = RandVec(rng, size_t(T * R), -0.4f, 0.4f);
    const auto Wuk_f32 = RandVec(rng, size_t(nh * Dq * R), -0.15f, 0.15f);
    const auto Wuv_f32 = RandVec(rng, size_t(nh * Dv * R), -0.15f, 0.15f);
    std::vector<__half> Wuk_h(Wuk_f32.size()), Wuv_h(Wuv_f32.size());
    for (size_t i = 0; i < Wuk_f32.size(); ++i) Wuk_h[i] = f32_to_f16(Wuk_f32[i]);
    for (size_t i = 0; i < Wuv_f32.size(); ++i) Wuv_h[i] = f32_to_f16(Wuv_f32[i]);

    // Quantize Ckv to FP8 E4M3FN and dequantize for CPU reference.
    std::vector<uint8_t> kv_fp8(size_t(T * R));
    std::vector<float> kv_sc(static_cast<size_t>(T)), kv_deq(size_t(T * R));
    for (int t = 0; t < T; ++t) {
      QuantizeLatentKvFp8(Ckv_raw.data() + size_t(t) * R, R, kv_fp8.data() + size_t(t) * R, &kv_sc[size_t(t)]);
      DequantizeLatentKvFp8(kv_fp8.data() + size_t(t) * R, kv_sc[size_t(t)], R, kv_deq.data() + size_t(t) * R);
    }

    // CPU causal reference using exact Wuk/Wuv FP16 values.
    std::vector<float> Wuk_q(Wuk_f32.size()), Wuv_q(Wuv_f32.size());
    for (size_t i = 0; i < Wuk_q.size(); ++i) Wuk_q[i] = __half2float(Wuk_h[i]);
    for (size_t i = 0; i < Wuv_q.size(); ++i) Wuv_q[i] = __half2float(Wuv_h[i]);
    std::vector<float> cpu_causal(size_t(T * nh * Dv), 0.0f);
    for (int t = 0; t < T; ++t) {
      std::vector<int> idx(size_t(t + 1));
      std::iota(idx.begin(), idx.end(), 0);
      MlaAbsorbedDecode(Q.data() + size_t(t) * nh * Dq, kv_deq.data(), Wuk_q.data(), Wuv_q.data(), nh, Dq, Dv, R, idx,
                        cpu_causal.data() + size_t(t) * nh * Dv);
    }

    DevBuf<float> d_q(Q), d_qabs(size_t(T * nh * R)), d_olat(size_t(T * nh * R)), d_out(size_t(T * nh * Dv));
    DevBuf<__half> d_wuk(Wuk_h), d_wuv(Wuv_h);
    DevBuf<uint8_t> d_kv(kv_fp8);
    DevBuf<float> d_ksc(kv_sc);

    hipLaunchKernelGGL(Glm5NextMlaAbsorbQWmmaKernel, dim3(R / 64, (T + 31) / 32, nh), dim3(128), 0, nullptr, d_q.ptr,
                       d_wuk.ptr, T, nh, Dq, R, d_qabs.ptr);
    hipLaunchKernelGGL(Glm5NextMlaFlashCausalWmmaKernel, dim3(nh, (T + 15) / 16), dim3(256), 0, nullptr, d_qabs.ptr,
                       d_kv.ptr, d_ksc.ptr, 0, T, nh, Dq, d_olat.ptr);
    hipLaunchKernelGGL(Glm5NextMlaUnabsorbVWmmaKernel, dim3(Dv / 64, (T + 63) / 64, nh), dim3(128), 0, nullptr,
                       d_olat.ptr, d_wuv.ptr, T, nh, Dv, R, d_out.ptr);
    HIP_CHECK(hipDeviceSynchronize());
    CheckParity("FlashMLA Causal WMMA end-to-end (T=40, R=512)", MaxAbsDiff(cpu_causal, d_out.ToHost()), 2.0e-2f);

    // 3. Batched DSA score + batched radix top-K + FlashMLA Sparse WMMA (16 heads sharing 1 FP8 KV decode!).
    const int qb = 4, bpos0 = 36, n_blocks = (T + kpool - 1) / kpool;
    const auto q_idx = RandVec(rng, size_t(qb * idx_h * idx_d), -0.5f, 0.5f);
    const auto w_idx = RandVec(rng, size_t(qb * idx_h), 0.1f, 1.0f);
    const auto kpool_f32 = RandVec(rng, size_t(n_blocks * idx_d), -0.5f, 0.5f);
    std::vector<uint16_t> kpool_bf16(kpool_f32.size());
    std::vector<float> kpool_q(kpool_f32.size());
    for (size_t i = 0; i < kpool_f32.size(); ++i) {
      kpool_bf16[i] = f32_to_bf16(kpool_f32[i]);
      kpool_q[i] = bf16_to_f32(kpool_bf16[i]);
    }
    std::vector<float> cpu_sparse(size_t(qb * nh * Dv), 0.0f);
    const int sel_stride = DsaSelectionStride(topk, kpool);
    std::vector<int> cpu_sel_all(size_t(qb * sel_stride), -1);
    std::vector<int> cpu_nsel(static_cast<size_t>(qb), 0);
    for (int q = 0; q < qb; ++q) {
      const auto sel = DsaIndexerSelectTopK(q_idx.data() + size_t(q) * idx_h * idx_d, w_idx.data() + size_t(q) * idx_h,
                                            kpool_q.data(), idx_h, idx_d, bpos0 + q, kpool, topk, true);
      cpu_nsel[static_cast<size_t>(q)] = static_cast<int>(sel.size());
      for (size_t i = 0; i < sel.size(); ++i) cpu_sel_all[size_t(q) * sel_stride + i] = sel[i];
      MlaAbsorbedDecode(Q.data() + size_t(bpos0 + q) * nh * Dq, kv_deq.data(), Wuk_q.data(), Wuv_q.data(), nh, Dq, Dv,
                        R, sel, cpu_sparse.data() + size_t(q) * nh * Dv);
    }

    DevBuf<float> d_qi(q_idx), d_wi(w_idx), d_bsc(size_t(qb * n_blocks));
    DevBuf<uint16_t> d_kp(kpool_bf16);
    DevBuf<int> d_selb(size_t(qb * sel_stride)), d_nselb(static_cast<size_t>(qb));
    DevBuf<float> d_sp_olat(size_t(qb * nh * R)), d_sp_out(size_t(qb * nh * Dv));
    hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchBf16Kernel, dim3(n_blocks), dim3(256), 0, nullptr, d_qi.ptr, d_wi.ptr,
                       d_kp.ptr, qb, bpos0, kpool, n_blocks, size_t(n_blocks), idx_h, idx_d, d_bsc.ptr);
    hipLaunchKernelGGL(Glm5NextDsaTopKSelectBatchKernel, dim3(qb), dim3(256), 0, nullptr, d_bsc.ptr, size_t(n_blocks),
                       qb, bpos0, kpool, topk, 1, sel_stride, d_selb.ptr, d_nselb.ptr);
    hipLaunchKernelGGL(Glm5NextMlaFlashSparseWmmaKernel, dim3(nh / 16, qb), dim3(256), 0, nullptr,
                       d_qabs.ptr + size_t(bpos0) * nh * R, d_kv.ptr, d_ksc.ptr, d_selb.ptr, d_nselb.ptr, qb, nh, Dq,
                       sel_stride, d_sp_olat.ptr);
    hipLaunchKernelGGL(Glm5NextMlaUnabsorbVWmmaKernel, dim3(Dv / 64, (qb + 63) / 64, nh), dim3(128), 0, nullptr,
                       d_sp_olat.ptr, d_wuv.ptr, qb, nh, Dv, R, d_sp_out.ptr);
    HIP_CHECK(hipDeviceSynchronize());

    const auto gpu_sel = d_selb.ToHost();
    const auto gpu_nsel = d_nselb.ToHost();
    int sel_mismatch = 0;
    for (int q = 0; q < qb; ++q) {
      if (gpu_nsel[static_cast<size_t>(q)] != cpu_nsel[static_cast<size_t>(q)]) {
        ++sel_mismatch;
        continue;
      }
      for (int i = 0; i < cpu_nsel[static_cast<size_t>(q)]; ++i) {
        if (gpu_sel[size_t(q) * sel_stride + i] != cpu_sel_all[size_t(q) * sel_stride + i]) ++sel_mismatch;
      }
    }
    CheckParity("Batched DSA Radix TopK mismatches", static_cast<float>(sel_mismatch), 0.0f);
    CheckParity("FlashMLA Sparse WMMA end-to-end (qb=4, 16-head)", MaxAbsDiff(cpu_sparse, d_sp_out.ToHost()), 2.0e-2f);

    // 4. Phase 5A: 8-warp zero-barrier batched FP8 MLA decode (B=1 vs B=4 bit-exact, dense causal AND sparse!).
    {
      Glm5NextMlaDecodeBatchArgs b4_dense{}, b4_sparse{};
      for (int q = 0; q < 4; ++q) {
        b4_dense.kv_fp8[q] = d_kv.ptr;
        b4_dense.kv_scale[q] = d_ksc.ptr;
        b4_dense.sel[q] = nullptr;
        b4_dense.n_sel_dev[q] = nullptr;
        b4_dense.fixed_n_sel[q] = bpos0 + q + 1;

        b4_sparse.kv_fp8[q] = d_kv.ptr;
        b4_sparse.kv_scale[q] = d_ksc.ptr;
        b4_sparse.sel[q] = d_selb.ptr + size_t(q) * sel_stride;
        b4_sparse.n_sel_dev[q] = d_nselb.ptr + q;
        b4_sparse.fixed_n_sel[q] = 0;
      }
      DevBuf<float> d_fast_dense(size_t(4 * nh * Dv)), d_fast_sparse(size_t(4 * nh * Dv)),
          d_fast_b1(size_t(4 * nh * Dv));
      hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<4>, dim3(nh), dim3(256), 0, nullptr,
                         d_q.ptr + size_t(bpos0) * nh * Dq, d_wuk.ptr, d_wuv.ptr, b4_dense, nh, Dq, Dv,
                         d_fast_dense.ptr);
      hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<4>, dim3(nh), dim3(256), 0, nullptr,
                         d_q.ptr + size_t(bpos0) * nh * Dq, d_wuk.ptr, d_wuv.ptr, b4_sparse, nh, Dq, Dv,
                         d_fast_sparse.ptr);
      for (int q = 0; q < 4; ++q) {
        Glm5NextMlaDecodeBatchArgs b1{};
        b1.kv_fp8[0] = d_kv.ptr;
        b1.kv_scale[0] = d_ksc.ptr;
        b1.sel[0] = nullptr;
        b1.n_sel_dev[0] = nullptr;
        b1.fixed_n_sel[0] = bpos0 + q + 1;
        hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<1>, dim3(nh), dim3(256), 0, nullptr,
                           d_q.ptr + size_t(bpos0 + q) * nh * Dq, d_wuk.ptr, d_wuv.ptr, b1, nh, Dq, Dv,
                           d_fast_b1.ptr + size_t(q) * nh * Dv);
      }
      HIP_CHECK(hipDeviceSynchronize());
      std::vector<float> cpu_causal_tail(cpu_causal.begin() + size_t(bpos0) * nh * Dv, cpu_causal.end());
      const auto gpu_fd = d_fast_dense.ToHost();
      const auto gpu_fs = d_fast_sparse.ToHost();
      const auto gpu_b1 = d_fast_b1.ToHost();
      CheckParity("MLA Fast 8-warp Decode B=4 dense vs CPU", MaxAbsDiff(cpu_causal_tail, gpu_fd), 1.0e-5f);
      CheckParity("MLA Fast 8-warp Decode B=4 sparse vs CPU", MaxAbsDiff(cpu_sparse, gpu_fs), 1.0e-5f);
      CheckParity("MLA Fast 8-warp Decode B=4 == B=1 bit-exact", MaxAbsDiff(gpu_b1, gpu_fd), 0.0f);
    }

    // 5. Phase 6B: 64-head Shared-KV FlashMLA (Causal + Sparse) with BF16 q_abs + Single-Pass F16 mHC Prefill!
    {
      const int nh64 = 64, T64 = 18, Dq64 = 32, Dv64 = 128, R64 = 512, topk64 = 12;
      const auto Q64 = RandVec(rng, size_t(T64 * nh64 * Dq64), -0.35f, 0.35f);
      const auto Ckv64 = RandVec(rng, size_t(T64 * R64), -0.35f, 0.35f);
      const auto Wuk64_f = RandVec(rng, size_t(nh64 * Dq64 * R64), -0.15f, 0.15f);
      const auto Wuv64_f = RandVec(rng, size_t(nh64 * Dv64 * R64), -0.15f, 0.15f);
      std::vector<__half> Wuk64_h(Wuk64_f.size()), Wuv64_h(Wuv64_f.size());
      std::vector<float> Wuk64_q(Wuk64_f.size()), Wuv64_q(Wuv64_f.size());
      for (size_t i = 0; i < Wuk64_f.size(); ++i) {
        Wuk64_h[i] = __float2half(Wuk64_f[i]);
        Wuk64_q[i] = __half2float(Wuk64_h[i]);
      }
      for (size_t i = 0; i < Wuv64_f.size(); ++i) {
        Wuv64_h[i] = __float2half(Wuv64_f[i]);
        Wuv64_q[i] = __half2float(Wuv64_h[i]);
      }
      std::vector<uint8_t> kv64_fp8(static_cast<size_t>(T64 * R64));
      std::vector<float> kv64_sc(static_cast<size_t>(T64));
      std::vector<float> kv64_deq(static_cast<size_t>(T64 * R64));
      for (int t = 0; t < T64; ++t) {
        QuantizeLatentKvFp8(Ckv64.data() + size_t(t) * R64, R64, kv64_fp8.data() + size_t(t) * R64,
                            &kv64_sc[static_cast<size_t>(t)]);
        DequantizeLatentKvFp8(kv64_fp8.data() + size_t(t) * R64, kv64_sc[static_cast<size_t>(t)], R64,
                              kv64_deq.data() + size_t(t) * R64);
      }
      std::vector<float> cpu_c64(size_t(T64 * nh64 * Dv64), 0.0f);
      for (int t = 0; t < T64; ++t) {
        std::vector<int> sel(static_cast<size_t>(t + 1));
        for (int i = 0; i <= t; ++i) sel[static_cast<size_t>(i)] = i;
        MlaAbsorbedDecode(Q64.data() + size_t(t) * nh64 * Dq64, kv64_deq.data(), Wuk64_q.data(), Wuv64_q.data(), nh64,
                          Dq64, Dv64, R64, sel, cpu_c64.data() + size_t(t) * nh64 * Dv64);
      }
      const int qb64 = 3, b0_64 = T64 - qb64;
      std::vector<int> h_sel64(size_t(qb64 * topk64), 0), h_nsel64(static_cast<size_t>(qb64), topk64);
      std::vector<float> cpu_s64(size_t(qb64 * nh64 * Dv64), 0.0f);
      for (int q = 0; q < qb64; ++q) {
        std::vector<int> sel;
        for (int i = 0; i < topk64; ++i) {
          int idx = (b0_64 + q - topk64 + 1) + i;
          h_sel64[size_t(q) * topk64 + i] = idx;
          sel.push_back(idx);
        }
        MlaAbsorbedDecode(Q64.data() + size_t(b0_64 + q) * nh64 * Dq64, kv64_deq.data(), Wuk64_q.data(), Wuv64_q.data(),
                          nh64, Dq64, Dv64, R64, sel, cpu_s64.data() + size_t(q) * nh64 * Dv64);
      }

      DevBuf<float> dq64(Q64), dksc64(kv64_sc), dolat64(size_t(T64 * nh64 * R64)), dout64(size_t(T64 * nh64 * Dv64));
      DevBuf<float> dsolat64(size_t(qb64 * nh64 * R64)), dsout64(size_t(qb64 * nh64 * Dv64));
      DevBuf<__half> dwuk64(Wuk64_h), dwuv64(Wuv64_h);
      DevBuf<uint8_t> dkv64(kv64_fp8);
      DevBuf<uint16_t> dqabs64(size_t(T64 * nh64 * R64));
      DevBuf<int> dsel64(h_sel64), dnsel64(h_nsel64);

      hipLaunchKernelGGL(Glm5NextMlaAbsorbQWmmaBf16Kernel<false>, dim3(R64 / 128, (T64 + 63) / 64, nh64), dim3(256), 0, nullptr,
                         dq64.ptr, dwuk64.ptr, T64, nh64, Dq64, R64, dqabs64.ptr);
      hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaKernel, dim3(T64), dim3(512), 0, nullptr, dqabs64.ptr, dkv64.ptr,
                         dksc64.ptr, nullptr, nullptr, 0, T64, 0, Dq64, dolat64.ptr);
      hipLaunchKernelGGL(Glm5NextMlaUnabsorbVWmmaKernel, dim3(Dv64 / 64, (T64 + 63) / 64, nh64), dim3(128), 0, nullptr,
                         dolat64.ptr, dwuv64.ptr, T64, nh64, Dv64, R64, dout64.ptr);
      hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaKernel, dim3(qb64), dim3(512), 0, nullptr,
                         dqabs64.ptr + size_t(b0_64) * nh64 * R64, dkv64.ptr, dksc64.ptr, dsel64.ptr, dnsel64.ptr,
                         b0_64, qb64, topk64, Dq64, dsolat64.ptr);
      hipLaunchKernelGGL(Glm5NextMlaUnabsorbVWmmaKernel, dim3(Dv64 / 64, (qb64 + 63) / 64, nh64), dim3(128), 0, nullptr,
                         dsolat64.ptr, dwuv64.ptr, qb64, nh64, Dv64, R64, dsout64.ptr);
      // Direct FP16 o_lat + 64x128 UnabsorbVWmmaF16Kernel parity check (4x lower o_lat DRAM traffic).
      DevBuf<__half> dolat64_h(size_t(T64 * nh64 * R64));
      DevBuf<float> dout64_f16(size_t(T64 * nh64 * Dv64));
      hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16Kernel, dim3(T64), dim3(512), 0, nullptr, dqabs64.ptr, dkv64.ptr,
                         dksc64.ptr, nullptr, nullptr, 0, T64, 0, Dq64, dolat64_h.ptr);
      hipLaunchKernelGGL(Glm5NextMlaUnabsorbVWmmaF16Kernel, dim3(Dv64 / 128, (T64 + 63) / 64, nh64), dim3(256), 0, nullptr,
                         dolat64_h.ptr, dwuv64.ptr, T64, nh64, Dv64, R64, dout64_f16.ptr);
      HIP_CHECK(hipDeviceSynchronize());
      CheckParity("FlashMLA 64-Head Shared-KV Causal (T=18, R=512)", MaxAbsDiff(cpu_c64, dout64.ToHost()), 2.0e-2f);
      CheckParity("FlashMLA 64-Head Shared-KV Causal F16-olat (T=18, R=512)", MaxAbsDiff(cpu_c64, dout64_f16.ToHost()),
                  2.0e-2f);
      CheckParity("FlashMLA 64-Head Shared-KV Sparse (qb=3, R=512)", MaxAbsDiff(cpu_s64, dsout64.ToHost()), 2.0e-2f);

      // Phase 7: BF16 WMMA DSA block scorer (32 heads x 128 dim) vs scalar batch reference.
      {
        const int qb_d = 4, kp_d = 4, pos0_d = 400, idx_h_d = 32, idx_d_d = 128;
        const int max_nb = (pos0_d + qb_d + kp_d - 1) / kp_d;
        const int stride_d = max_nb + 16;
        const auto q_idx = RandVec(rng, size_t(qb_d * idx_h_d * idx_d_d), -0.5f, 0.5f);
        const auto w_idx = RandVec(rng, size_t(qb_d * idx_h_d), -0.5f, 0.5f);
        const auto kpool_f = RandVec(rng, size_t(max_nb * idx_d_d), -0.5f, 0.5f);
        auto f32_to_bf16 = [](float f) -> uint16_t {
          uint32_t u = 0;
          std::memcpy(&u, &f, 4);
          return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };
        std::vector<uint16_t> kpool_b(kpool_f.size());
        for (size_t i = 0; i < kpool_f.size(); ++i) kpool_b[i] = f32_to_bf16(kpool_f[i]);
        DevBuf<float> dq_i(q_idx), dw_i(w_idx), dsc_ref(size_t(qb_d * stride_d)), dsc_wmma(size_t(qb_d * stride_d));
        DevBuf<uint16_t> dkp(kpool_b);
        hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchBf16Kernel, dim3(max_nb), dim3(256), 0, nullptr, dq_i.ptr, dw_i.ptr,
                           dkp.ptr, qb_d, pos0_d, kp_d, max_nb, stride_d, idx_h_d, idx_d_d, dsc_ref.ptr);
        hipLaunchKernelGGL(Glm5NextDsaScoreBlocksWmmaBf16BatchedKernel<8>,
                           dim3((max_nb + 63) / 64, (qb_d + 7) / 8), dim3(256), 0, nullptr,
                           dq_i.ptr, dw_i.ptr, dkp.ptr, qb_d, pos0_d, kp_d, max_nb, stride_d, dsc_wmma.ptr);
        HIP_CHECK(hipDeviceSynchronize());
        const auto href = dsc_ref.ToHost();
        const auto hwmma = dsc_wmma.ToHost();
        float max_d = 0.0f;
        for (int q = 0; q < qb_d; ++q) {
          const int nb_q = (pos0_d + q + 1 + kp_d - 1) / kp_d;
          for (int b = 0; b < nb_q; ++b) {
            max_d = std::max(max_d, std::fabs(href[size_t(q) * stride_d + b] - hwmma[size_t(q) * stride_d + b]));
          }
        }
        CheckParity("Phase 7 DSA ScoreBlocks WMMA BF16 (32h x 128d)", max_d, 2.0e-2f);
      }

      // Phase 7 (C1 + M1): 8-wave 64x128 LinearF16Wmma (O=512, O=200, O=64) + Fused KdaFbLogDecayWmma
      // checked directly against cpu_ref.h::KdaLogDecay AND unfused LinearF16Wmma + Glm5NextKdaLogDecayKernel
      // across lower_bound=-5.0f, lower_bound=0.0f, and dt_bias_per_head=1!
      {
        const int T_f = 70, in_f = 64, nh_f = 4, hd_f = 128, kw_f = nh_f * hd_f;
        const auto x_f = RandVec(rng, size_t(T_f * in_f), -0.4f, 0.4f);
        const auto w_f = RandVec(rng, size_t(kw_f * in_f), -0.3f, 0.3f);
        const auto alog_f = RandVec(rng, size_t(nh_f), -1.0f, 0.4f);
        const auto dtb_f = RandVec(rng, size_t(kw_f), -0.8f, 0.8f);
        const auto dtb_h = RandVec(rng, size_t(nh_f), -0.8f, 0.8f);
        std::vector<__half> w_fh(w_f.size());
        for (size_t i = 0; i < w_f.size(); ++i) w_fh[i] = __float2half(w_f[i]);
        std::vector<float> cpu_lin(size_t(T_f * kw_f), 0.0f);
        std::vector<float> cpu_lg_neg(size_t(T_f * kw_f), 0.0f), cpu_lg_zero(size_t(T_f * kw_f), 0.0f),
            cpu_lg_ph(size_t(T_f * kw_f), 0.0f);
        for (int t = 0; t < T_f; ++t) {
          for (int o = 0; o < kw_f; ++o) {
            float acc = 0.0f;
            for (int k = 0; k < in_f; ++k) {
              acc += __half2float(__float2half(x_f[size_t(t) * in_f + k])) * __half2float(w_fh[size_t(o) * in_f + k]);
            }
            const size_t idx = size_t(t) * kw_f + o;
            const int h = o / hd_f;
            cpu_lin[idx] = acc;
            cpu_lg_neg[idx] = KdaLogDecay(acc, alog_f[h], dtb_f[o], -5.0f);
            cpu_lg_zero[idx] = KdaLogDecay(acc, alog_f[h], dtb_f[o], 0.0f);
            cpu_lg_ph[idx] = KdaLogDecay(acc, alog_f[h], dtb_h[h], -5.0f);
          }
        }
        DevBuf<float> dx_f(x_f), dalog(alog_f), ddtb(dtb_f), ddtb_h(dtb_h), dlin(size_t(T_f * kw_f));
        DevBuf<float> dlg_neg(size_t(T_f * kw_f)), dlg_zero(size_t(T_f * kw_f)), dlg_ph(size_t(T_f * kw_f));
        DevBuf<float> dlg_unfused_neg(size_t(T_f * kw_f)), dlg_unfused_zero(size_t(T_f * kw_f)),
            dlg_unfused_ph(size_t(T_f * kw_f));
        DevBuf<__half> dw_f(w_fh);
        const dim3 g_kw((kw_f + 127) / 128, (T_f + 63) / 64);
        const unsigned lg_blks = static_cast<unsigned>((size_t(T_f) * size_t(kw_f) + 255u) / 256u);
        hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, g_kw, dim3(256), 0, nullptr,
                           dw_f.ptr, dx_f.ptr, T_f, kw_f, in_f, dlin.ptr);
        hipLaunchKernelGGL(Glm5NextKdaFbLogDecayWmmaKernel, g_kw, dim3(256), 0, nullptr,
                           dw_f.ptr, dx_f.ptr, dalog.ptr, ddtb.ptr, T_f, in_f, nh_f, hd_f, 0, -5.0f, dlg_neg.ptr);
        hipLaunchKernelGGL(Glm5NextKdaLogDecayKernel, dim3(lg_blks), dim3(256), 0, nullptr,
                           dlin.ptr, dalog.ptr, ddtb.ptr, T_f, nh_f, hd_f, 0, -5.0f, dlg_unfused_neg.ptr);
        hipLaunchKernelGGL(Glm5NextKdaFbLogDecayWmmaKernel, g_kw, dim3(256), 0, nullptr,
                           dw_f.ptr, dx_f.ptr, dalog.ptr, ddtb.ptr, T_f, in_f, nh_f, hd_f, 0, 0.0f, dlg_zero.ptr);
        hipLaunchKernelGGL(Glm5NextKdaLogDecayKernel, dim3(lg_blks), dim3(256), 0, nullptr,
                           dlin.ptr, dalog.ptr, ddtb.ptr, T_f, nh_f, hd_f, 0, 0.0f, dlg_unfused_zero.ptr);
        hipLaunchKernelGGL(Glm5NextKdaFbLogDecayWmmaKernel, g_kw, dim3(256), 0, nullptr,
                           dw_f.ptr, dx_f.ptr, dalog.ptr, ddtb_h.ptr, T_f, in_f, nh_f, hd_f, 1, -5.0f, dlg_ph.ptr);
        hipLaunchKernelGGL(Glm5NextKdaLogDecayKernel, dim3(lg_blks), dim3(256), 0, nullptr,
                           dlin.ptr, dalog.ptr, ddtb_h.ptr, T_f, nh_f, hd_f, 1, -5.0f, dlg_unfused_ph.ptr);
        // Non-128-multiple O=200 and sub-128 O=64 LinearF16Wmma boundary checks.
        for (int O_b : {200, 64}) {
          std::vector<float> cpu_ob(size_t(T_f * O_b), 0.0f);
          for (int t = 0; t < T_f; ++t) {
            for (int o = 0; o < O_b; ++o) cpu_ob[size_t(t) * O_b + o] = cpu_lin[size_t(t) * kw_f + o];
          }
          DevBuf<float> dob(size_t(T_f * O_b));
          hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, dim3((O_b + 127) / 128, (T_f + 63) / 64), dim3(256), 0,
                             nullptr, dw_f.ptr, dx_f.ptr, T_f, O_b, in_f, dob.ptr);
          HIP_CHECK(hipDeviceSynchronize());
          CheckParity(O_b == 200 ? "Phase 7 LinearF16Wmma 64x128 (T=70, O=200)"
                                 : "Phase 7 LinearF16Wmma 64x128 (T=70, O=64)",
                      MaxAbsDiff(cpu_ob, dob.ToHost()), 5.0e-3f);
        }
        HIP_CHECK(hipDeviceSynchronize());
        CheckParity("Phase 7 LinearF16Wmma 64x128 (T=70, O=512)", MaxAbsDiff(cpu_lin, dlin.ToHost()), 5.0e-3f);
        CheckParity("C1 KdaFbLogDecayWmma (lb=-5) vs KdaLogDecay CPU", MaxAbsDiff(cpu_lg_neg, dlg_neg.ToHost()), 5.0e-3f);
        CheckParity("C1 KdaFbLogDecayWmma (lb=-5) vs Unfused GPU", MaxAbsDiff(dlg_unfused_neg.ToHost(), dlg_neg.ToHost()),
                    1.0e-5f);
        CheckParity("C1 KdaFbLogDecayWmma (lb=0) vs KdaLogDecay CPU", MaxAbsDiff(cpu_lg_zero, dlg_zero.ToHost()), 5.0e-3f);
        CheckParity("C1 KdaFbLogDecayWmma (lb=0) vs Unfused GPU", MaxAbsDiff(dlg_unfused_zero.ToHost(), dlg_zero.ToHost()),
                    1.0e-5f);
        CheckParity("C1 KdaFbLogDecayWmma (dt_bias_per_head=1) vs CPU", MaxAbsDiff(cpu_lg_ph, dlg_ph.ToHost()), 5.0e-3f);
        CheckParity("C1 KdaFbLogDecayWmma (dt_bias_per_head=1) vs Unfused",
                    MaxAbsDiff(dlg_unfused_ph.ToHost(), dlg_ph.ToHost()), 1.0e-5f);
      }

      // M1: AbsorbQWmmaBf16 + Flash64HeadWmmaF16 + UnabsorbVWmmaF16 crossing T=64 tile boundary (T=70)!
      {
        const int nh70 = 64, T70 = 70, Dq70 = 32, Dv70 = 128, R70 = 512;
        const auto Q70 = RandVec(rng, size_t(T70 * nh70 * Dq70), -0.35f, 0.35f);
        const auto Ckv70 = RandVec(rng, size_t(T70 * R70), -0.35f, 0.35f);
        const auto Wuk70_f = RandVec(rng, size_t(nh70 * Dq70 * R70), -0.15f, 0.15f);
        const auto Wuv70_f = RandVec(rng, size_t(nh70 * Dv70 * R70), -0.15f, 0.15f);
        std::vector<__half> Wuk70_h(Wuk70_f.size()), Wuv70_h(Wuv70_f.size());
        std::vector<float> Wuk70_q(Wuk70_f.size()), Wuv70_q(Wuv70_f.size());
        for (size_t i = 0; i < Wuk70_f.size(); ++i) { Wuk70_h[i] = __float2half(Wuk70_f[i]); Wuk70_q[i] = __half2float(Wuk70_h[i]); }
        for (size_t i = 0; i < Wuv70_f.size(); ++i) { Wuv70_h[i] = __float2half(Wuv70_f[i]); Wuv70_q[i] = __half2float(Wuv70_h[i]); }
        std::vector<uint8_t> kv70_fp8(size_t(T70 * R70));
        std::vector<float> kv70_sc(T70), kv70_deq(size_t(T70 * R70));
        for (int t = 0; t < T70; ++t) {
          QuantizeLatentKvFp8(Ckv70.data() + size_t(t) * R70, R70, kv70_fp8.data() + size_t(t) * R70, &kv70_sc[t]);
          DequantizeLatentKvFp8(kv70_fp8.data() + size_t(t) * R70, kv70_sc[t], R70, kv70_deq.data() + size_t(t) * R70);
        }
        DevBuf<float> dq70(Q70), dksc70(kv70_sc), dout70(size_t(T70 * nh70 * Dv70));
        DevBuf<__half> dwuk70(Wuk70_h), dwuv70(Wuv70_h), dolat70_h(size_t(T70 * nh70 * R70));
        DevBuf<uint8_t> dkv70(kv70_fp8);
        DevBuf<uint16_t> dqabs70(size_t(T70 * nh70 * R70));
        hipLaunchKernelGGL(Glm5NextMlaAbsorbQWmmaBf16Kernel<false>, dim3(R70 / 128, (T70 + 63) / 64, nh70), dim3(256), 0, nullptr,
                           dq70.ptr, dwuk70.ptr, T70, nh70, Dq70, R70, dqabs70.ptr);
        hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16Kernel, dim3(T70), dim3(512), 0, nullptr, dqabs70.ptr, dkv70.ptr,
                           dksc70.ptr, nullptr, nullptr, 0, T70, 0, Dq70, dolat70_h.ptr);
        hipLaunchKernelGGL(Glm5NextMlaUnabsorbVWmmaF16Kernel, dim3(Dv70 / 128, (T70 + 63) / 64, nh70), dim3(256), 0, nullptr,
                           dolat70_h.ptr, dwuv70.ptr, T70, nh70, Dv70, R70, dout70.ptr);
        HIP_CHECK(hipDeviceSynchronize());
        const auto h_out70 = dout70.ToHost();
        float max_e70 = 0.0f;
        for (int t : {0, 15, 63, 64, 69}) {
          std::vector<int> sel(size_t(t + 1));
          std::iota(sel.begin(), sel.end(), 0);
          std::vector<float> cpu_row(size_t(nh70 * Dv70), 0.0f);
          MlaAbsorbedDecode(Q70.data() + size_t(t) * nh70 * Dq70, kv70_deq.data(), Wuk70_q.data(), Wuv70_q.data(), nh70,
                            Dq70, Dv70, R70, sel, cpu_row.data());
          for (size_t i = 0; i < cpu_row.size(); ++i) {
            max_e70 = std::max(max_e70, std::fabs(cpu_row[i] - h_out70[size_t(t) * nh70 * Dv70 + i]));
          }
        }
        CheckParity("M1 AbsorbQ/Flash64F16/UnabsorbVF16 tile boundary (T=70)", max_e70, 2.0e-2f);
      }

      // M1: Multi-slot 1-launch KdaDecodeGateNormBatchBf16Kernel at B=8, unequal tc[b], non-null snap0/1/2 (uint4 @ hd=128)!
      {
        const int B_k = 8, nh_k = 2, hd_k = 128, kw_k = nh_k * hd_k;
        const int tc_arr[8] = {1, 2, 3, 4, 1, 3, 2, 4};
        int off_arr[8];
        int T_k = 0;
        for (int b = 0; b < B_k; ++b) { off_arr[b] = T_k; T_k += tc_arr[b]; }
        const auto qk = RandVec(rng, size_t(T_k * kw_k), -0.3f, 0.3f);
        const auto kk = RandVec(rng, size_t(T_k * kw_k), -0.3f, 0.3f);
        const auto vk = RandVec(rng, size_t(T_k * kw_k), -0.3f, 0.3f);
        const auto lgk = RandVec(rng, size_t(T_k * kw_k), -1.0f, -0.05f);
        const auto bk = RandVec(rng, size_t(T_k * nh_k), 0.1f, 0.9f);
        const auto gk = RandVec(rng, size_t(T_k * kw_k), -0.5f, 0.5f);
        const auto onk = RandVec(rng, size_t(hd_k), 0.8f, 1.2f);
        auto f32_to_bf16 = [](float f) -> uint16_t {
          uint32_t u = 0;
          std::memcpy(&u, &f, 4);
          return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };
        const size_t s_elems = size_t(nh_k * hd_k * hd_k);
        std::vector<uint16_t> s_init_all(size_t(B_k) * s_elems);
        for (size_t i = 0; i < s_init_all.size(); ++i) s_init_all[i] = f32_to_bf16(0.01f * float((i % 23) - 11));
        DevBuf<float> dqk(qk), dkk(kk), dvk(vk), dlgk(lgk), dbk(bk), dgk(gk), donk(onk);
        DevBuf<float> dout_ref(size_t(T_k * kw_k)), dout_bat(size_t(T_k * kw_k));
        DevBuf<uint16_t> ds_ref(s_init_all), ds_bat(s_init_all);
        std::vector<uint16_t> z_snaps(size_t(B_k) * s_elems, 0u);
        const size_t vec_st_k = Align256(size_t(kw_k) * sizeof(float));
        const size_t beta_st_k = Align256(size_t(nh_k) * sizeof(float));
        const size_t step_st_k = 3u * vec_st_k + beta_st_k;
        const size_t slot_rp_k = 3u * step_st_k;
        std::vector<uint8_t> z_replay(size_t(B_k) * slot_rp_k, 0u);
        DevBuf<uint16_t> dsnap0_r(z_snaps), dsnap0_b(z_snaps);
        DevBuf<uint8_t> dreplay_r(z_replay), dreplay_b(z_replay);
        const float sc_k = 1.0f / std::sqrt(float(hd_k));
        Glm5NextKdaBatchSlotArgs kargs{};
        for (int b = 0; b < B_k; ++b) {
          const int off_b = off_arr[b];
          const int tc_b = tc_arr[b];
          hipLaunchKernelGGL(Glm5NextKdaDecodeGateNormBf16Kernel, dim3(nh_k), dim3(128), 0, nullptr,
                             dqk.ptr + size_t(off_b) * kw_k, dkk.ptr + size_t(off_b) * kw_k,
                             dvk.ptr + size_t(off_b) * kw_k, dlgk.ptr + size_t(off_b) * kw_k,
                             dbk.ptr + size_t(off_b) * nh_k, dgk.ptr + size_t(off_b) * kw_k, donk.ptr, tc_b, nh_k, hd_k,
                             1, sc_k, 1e-6f, ds_ref.ptr + size_t(b) * s_elems, dout_ref.ptr + size_t(off_b) * kw_k,
                             dsnap0_r.ptr + size_t(b) * s_elems, dreplay_r.ptr + size_t(b) * slot_rp_k, step_st_k,
                             vec_st_k);
          kargs.state_bf16[b] = ds_bat.ptr + size_t(b) * s_elems;
          kargs.snap0[b] = dsnap0_b.ptr + size_t(b) * s_elems;
          kargs.replay_base[b] = dreplay_b.ptr + size_t(b) * slot_rp_k;
          kargs.replay_step_stride[b] = step_st_k;
          kargs.vec_stride[b] = vec_st_k;
          kargs.off[b] = off_b;
          kargs.tc[b] = tc_b;
        }
        hipLaunchKernelGGL(Glm5NextKdaDecodeGateNormBatchBf16Kernel, dim3(nh_k, B_k), dim3(128), 0, nullptr,
                           dqk.ptr, dkk.ptr, dvk.ptr, dlgk.ptr, dbk.ptr, dgk.ptr, donk.ptr, kargs, B_k, nh_k, hd_k, 1,
                           sc_k, 1e-6f, dout_bat.ptr);
        HIP_CHECK(hipDeviceSynchronize());
        CheckParity("M1 KdaDecodeGateNormBatch B=8 unequal tc bit-exact out",
                    MaxAbsDiff(dout_ref.ToHost(), dout_bat.ToHost()), 0.0f);
        auto max_u16_diff = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) -> float {
          for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) return 1.0f;
          return 0.0f;
        };
        CheckParity("M1 KdaDecodeGateNormBatch B=8 final state bit-exact",
                    max_u16_diff(ds_ref.ToHost(), ds_bat.ToHost()), 0.0f);
        const auto rpr = dreplay_r.ToHost(), rpb = dreplay_b.ToHost();
        CheckParity("M1 KdaDecodeGateNormBatch B=8 snap0 + replay bit-exact",
                    std::max(max_u16_diff(dsnap0_r.ToHost(), dsnap0_b.ToHost()),
                             std::memcmp(rpr.data(), rpb.data(), rpr.size()) == 0 ? 0.0f : 1.0f),
                    0.0f);
      }

      // M1: Glm5NextExl3StreamGemvKernel<8>/<16> (S=2, S=4, K=6, bias!=null, out_stride>out_dim, rows=8,16,17) == R=1 bit-exact!
      {
        const int I_e = 512, O_e = 256, O_st = O_e + 32, K_e = 6;
        const int A_e = I_e / 16, B_e = O_e / 16, T_e = 8 * K_e;
        std::vector<uint32_t> h_tiles(size_t(B_e) * size_t(A_e) * size_t(T_e));
        for (size_t i = 0; i < h_tiles.size(); ++i) h_tiles[i] = static_cast<uint32_t>(rng());
        const auto h_suh_f = RandVec(rng, size_t(I_e), 0.7f, 1.3f);
        const auto h_svh_f = RandVec(rng, size_t(O_e), 0.7f, 1.3f);
        const auto h_bias = RandVec(rng, size_t(O_e), -0.25f, 0.25f);
        std::vector<__half> h_suh(I_e), h_svh(O_e);
        for (int i = 0; i < I_e; ++i) h_suh[i] = __float2half(h_suh_f[i]);
        for (int i = 0; i < O_e; ++i) h_svh[i] = __float2half(h_svh_f[i]);
        const auto h_x17 = RandVec(rng, size_t(17 * I_e), -0.4f, 0.4f);

        DevBuf<uint32_t> d_tiles(h_tiles);
        DevBuf<__half> d_suh(h_suh), d_svh(h_svh), d_xh(size_t(17 * I_e));
        DevBuf<float> d_bias(h_bias), d_x17(h_x17);
        DevBuf<float> d_part(size_t(17 * 4 * O_e));
        std::vector<unsigned> z_done(size_t(O_e / 128), 0u);
        DevBuf<unsigned> d_done(z_done);
        Glm5NextLinearRef lin{I_e, O_e, K_e, d_tiles.ptr, d_suh.ptr, d_svh.ptr, nullptr, d_bias.ptr};
        Glm5NextExl3Scratch sc{};
        sc.xh = d_xh.ptr;
        sc.partial = d_part.ptr;
        sc.done = d_done.ptr;
        sc.max_io = size_t(O_e);
        sc.max_in_io = size_t(I_e);
        sc.partial_elems = size_t(17 * 4 * O_e);
        sc.exl3_r = 17;

        // Exercise both activation slots and a partially occupied second row group with each K split.
        for (int S_t : {1, 2, 4}) {
          DevBuf<float> d_ref16(size_t(16 * O_st));
          for (int r = 0; r < 16; ++r) {
            hipLaunchKernelGGL(Glm5NextExl3InDirectKernel, dim3((I_e / 128 + 7) / 8), dim3(256), 0, nullptr,
                               d_x17.ptr + size_t(r) * I_e, d_suh.ptr, d_xh.ptr, 1, I_e);
            const size_t lds_1 = size_t((A_e / S_t) * 8) * sizeof(uint32_t);
            hipLaunchKernelGGL((Glm5NextExl3FusedGemvKernel<1, false>), dim3(O_e / 128, S_t), dim3(256), lds_1, nullptr,
                               d_tiles.ptr, d_suh.ptr, d_svh.ptr, d_bias.ptr, d_x17.ptr + size_t(r) * I_e, d_xh.ptr,
                               d_part.ptr, d_done.ptr, d_ref16.ptr + size_t(r) * O_st, I_e, O_e, O_st, K_e, S_t);
          }
          HIP_CHECK(hipDeviceSynchronize());
          const auto h_ref16 = d_ref16.ToHost();
          for (int n_rows : {8, 13, 14, 15, 16}) {
            DevBuf<float> d_str(size_t(n_rows * O_st));
            hipLaunchKernelGGL(Glm5NextExl3InDirectKernel, dim3((n_rows * (I_e / 128) + 7) / 8), dim3(256), 0, nullptr,
                               d_x17.ptr, d_suh.ptr, d_xh.ptr, n_rows, I_e);
            if (n_rows <= 8) {
              hipLaunchKernelGGL(Glm5NextExl3StreamGemvKernel<8>, dim3(O_e / 128, S_t), dim3(256), 0, nullptr,
                                 d_tiles.ptr, d_svh.ptr, d_bias.ptr, d_xh.ptr, d_part.ptr, d_done.ptr, d_str.ptr,
                                 I_e, O_e, O_st, K_e, S_t, n_rows);
            } else {
              hipLaunchKernelGGL(Glm5NextExl3StreamGemvKernel<16>, dim3(O_e / 128, S_t), dim3(256), 0, nullptr,
                                 d_tiles.ptr, d_svh.ptr, d_bias.ptr, d_xh.ptr, d_part.ptr, d_done.ptr, d_str.ptr,
                                 I_e, O_e, O_st, K_e, S_t, n_rows);
            }
            HIP_CHECK(hipDeviceSynchronize());
            const auto h_str = d_str.ToHost();
            bool same_bits = true;
            for (int r = 0; r < n_rows; ++r) {
              const size_t off = size_t(r) * O_st;
              same_bits &= std::memcmp(h_ref16.data() + off, h_str.data() + off, O_e * sizeof(float)) == 0;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "M1 StreamGemv<%d> S=%d rows=%d K=6 bias+stride == R=1",
                          n_rows <= 8 ? 8 : 16, S_t, n_rows);
            CheckParity(lbl, same_bits ? 0.0f : 1.0f, 0.0f);
          }
        }
        // Launcher check for rows=17 (16 + 1 split) with exact_decode=true vs R=1.
        DevBuf<float> d_ref17(size_t(17 * O_st)), d_out17(size_t(17 * O_st));
        for (int r = 0; r < 17; ++r) {
          LaunchGlm5NextLinear(lin, d_x17.ptr + size_t(r) * I_e, 1, O_st, d_ref17.ptr + size_t(r) * O_st, sc, nullptr, true);
        }
        LaunchGlm5NextLinear(lin, d_x17.ptr, 17, O_st, d_out17.ptr, sc, nullptr, true);
        HIP_CHECK(hipDeviceSynchronize());
        const auto hr17 = d_ref17.ToHost(), ho17 = d_out17.ToHost();
        float md17 = 0.0f;
        for (int r = 0; r < 17; ++r) {
          for (int c = 0; c < O_e; ++c) md17 = std::max(md17, std::fabs(hr17[size_t(r) * O_st + c] - ho17[size_t(r) * O_st + c]));
        }
        CheckParity("M1 LaunchGlm5NextLinear exact_decode rows=17 == R=1", md17, 0.0f);
      }

      // M1: Glm5NextMoeGroupedWmmaHalf8W128Kernel (8-wave RM=1..8) + GroupedIn + GroupedMid across live=2..8 AND cnt=145 (K=25 & K=35)
      //     AND Glm5NextMoeDedupSmallBatchKernel + DedupHalfGemv at T=16 (n_tk=128, cnt in 9..16) == R=1 bit-exact!
      {
        const int H_m = 256, I_m = 128, E_m = 10;
        const int A_h = H_m / 16, B_i = I_m / 16, A_i = I_m / 16, B_h = H_m / 16;
        const int T25 = crucible::TileDwords(25), T35 = crucible::TileDwords(35);
        std::vector<uint32_t> t_gu25(size_t(B_i) * A_h * T25), t_gu35(size_t(B_i) * A_h * T35);
        std::vector<uint32_t> t_dn25(size_t(B_h) * A_i * T25), t_dn35(size_t(B_h) * A_i * T35);
        for (auto& w : t_gu25) w = static_cast<uint32_t>(rng());
        for (auto& w : t_gu35) w = static_cast<uint32_t>(rng());
        for (auto& w : t_dn25) w = static_cast<uint32_t>(rng());
        for (auto& w : t_dn35) w = static_cast<uint32_t>(rng());
        std::vector<__half> sh_h(H_m), sh_i(I_m);
        for (int i = 0; i < H_m; ++i) sh_h[i] = __float2half(0.12f + 0.04f * float(i & 7) / 7.0f);
        for (int i = 0; i < I_m; ++i) sh_i[i] = __float2half(0.12f + 0.04f * float(i & 7) / 7.0f);
        DevBuf<uint32_t> d_gu25(t_gu25), d_gu35(t_gu35), d_dn25(t_dn25), d_dn35(t_dn35);
        DevBuf<__half> d_sh_h(sh_h), d_sh_i(sh_i);

        // Even experts use K=25, odd experts use K=35 so both half-widths exercise live=2..8 AND cnt=145!
        std::vector<Glm5NextDeviceExpert> h_exps(E_m);
        for (int e = 0; e < E_m; ++e) {
          const bool is35 = (e & 1) != 0;
          const int lk = is35 ? 35 : 25;
          h_exps[e].gate = Glm5NextLinearRef{H_m, I_m, lk, is35 ? d_gu35.ptr : d_gu25.ptr, d_sh_h.ptr, d_sh_i.ptr, nullptr, nullptr};
          h_exps[e].up = h_exps[e].gate;
          h_exps[e].down = Glm5NextLinearRef{I_m, H_m, lk, is35 ? d_dn35.ptr : d_dn25.ptr, d_sh_i.ptr, d_sh_h.ptr, nullptr, nullptr};
        }
        DevBuf<Glm5NextDeviceExpert> d_exps(h_exps);

        // Build routing with counts: e0(K25)=20 (live=2), e1(K35)=36 (live=3), e2(K25)=52 (live=4), e3(K35)=68 (live=5),
        // e4(K25)=84 (live=6), e5(K35)=100 (live=7), e6(K25)=120 (live=8), e7(K35)=145 (m0=0..128 + m0=128..145),
        // e8(K25)=145 (m0=0..128 + m0=128..145), e9(K35)=22 (live=2) -> total tk = 792 = 99 tokens x K=8!
        const int target_cnts[10] = {20, 36, 52, 68, 84, 100, 120, 145, 145, 22};
        const int T_grp = 99, K_grp = 8, tk_grp = T_grp * K_grp;
        std::vector<int> h_ids_grp;
        h_ids_grp.reserve(tk_grp);
        for (int e = 0; e < E_m; ++e) {
          for (int c = 0; c < target_cnts[e]; ++c) h_ids_grp.push_back(e);
        }
        const auto h_wt_grp = RandVec(rng, size_t(tk_grp), 0.1f, 0.5f);
        const auto h_x_grp = RandVec(rng, size_t(T_grp * H_m), -0.35f, 0.35f);
        DevBuf<int> d_ids_grp(h_ids_grp), d_tok_row(tk_grp), d_exp_row(tk_grp), d_row_tk(tk_grp);
        DevBuf<int> d_tcnts(6 + 2 * kMoeMaxExperts);
        const int cap_b = 256;
        DevBuf<Glm5NextMoeWmmaTask> d_tasks(6 * cap_b);
        DevBuf<float> d_wt_grp(h_wt_grp), d_x_grp(h_x_grp), d_out_grp(size_t(T_grp * H_m)), d_out_ref(size_t(T_grp * H_m));
        DevBuf<__half> d_xh_g(size_t(tk_grp * H_m)), d_xh_u(size_t(tk_grp * H_m)), d_xh_d(size_t(tk_grp * I_m));
        DevBuf<__half> d_pg_h(size_t(tk_grp * I_m)), d_pu_h(size_t(tk_grp * I_m)), d_pd_h(size_t(tk_grp * H_m));
        DevBuf<float> d_pg_f(size_t(tk_grp * I_m)), d_pu_f(size_t(tk_grp * I_m)), d_pd_f(size_t(tk_grp * H_m));

        // Check that the short and long tasks use the same grouped row indices.
        hipLaunchKernelGGL(Glm5NextMoeBuildGroupedTasksKernel, dim3(1), dim3(256), 0, nullptr, d_ids_grp.ptr, d_exps.ptr,
                           T_grp, K_grp, E_m, H_m, I_m, cap_b, d_tok_row.ptr, d_exp_row.ptr, d_row_tk.ptr, d_tasks.ptr,
                           d_tcnts.ptr);
        const int* d_es = d_tcnts.ptr + 6;
        const int* d_ec = d_tcnts.ptr + 6 + kMoeMaxExperts;
        hipLaunchKernelGGL(Glm5NextMoeGroupedInKernel, dim3(H_m / 128, (tk_grp + 7) / 8), dim3(256), 0, nullptr,
                           d_x_grp.ptr, d_exps.ptr, d_tok_row.ptr, d_exp_row.ptr, d_es, d_ec, tk_grp, H_m, d_xh_g.ptr, d_xh_u.ptr);
        const int max_m = E_m + tk_grp / 256;
        hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf4W64Kernel, dim3(max_m * (I_m / 128)), dim3(128), 0, nullptr,
                           d_exps.ptr, d_tasks.ptr, d_tcnts.ptr, d_xh_g.ptr, d_pg_h.ptr, H_m, I_m, 0);
        hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf8W128Kernel, dim3(max_m * (I_m / 128)), dim3(256), 0, nullptr,
                           d_exps.ptr, d_tasks.ptr + cap_b, d_tcnts.ptr + 1, d_xh_g.ptr, d_pg_h.ptr, H_m, I_m, 0);
        hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf4W64Kernel, dim3(max_m * (I_m / 128)), dim3(128), 0, nullptr,
                           d_exps.ptr, d_tasks.ptr, d_tcnts.ptr, d_xh_u.ptr, d_pu_h.ptr, H_m, I_m, 1);
        hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf8W128Kernel, dim3(max_m * (I_m / 128)), dim3(256), 0, nullptr,
                           d_exps.ptr, d_tasks.ptr + cap_b, d_tcnts.ptr + 1, d_xh_u.ptr, d_pu_h.ptr, H_m, I_m, 1);
        hipLaunchKernelGGL(Glm5NextMoeGroupedMidKernel, dim3(I_m / 128, (tk_grp + 7) / 8), dim3(256), 0, nullptr,
                           d_exps.ptr, d_exp_row.ptr, d_es, d_ec, d_pg_h.ptr, d_pu_h.ptr, tk_grp, I_m, 10.0f, d_xh_d.ptr);
        hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf4W64Kernel, dim3(max_m * (H_m / 128)), dim3(128), 0, nullptr,
                           d_exps.ptr, d_tasks.ptr + 3 * cap_b, d_tcnts.ptr + 3, d_xh_d.ptr, d_pd_h.ptr, I_m, H_m, 2);
        hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf8W128Kernel, dim3(max_m * (H_m / 128)), dim3(256), 0, nullptr,
                           d_exps.ptr, d_tasks.ptr + 4 * cap_b, d_tcnts.ptr + 4, d_xh_d.ptr, d_pd_h.ptr, I_m, H_m, 2);
        hipLaunchKernelGGL(Glm5NextMoeGroupedCombineKernel, dim3((T_grp * (H_m / 128) + 7) / 8), dim3(256), 0, nullptr,
                           d_exps.ptr, d_ids_grp.ptr, d_wt_grp.ptr, d_row_tk.ptr, d_pd_h.ptr, nullptr, T_grp, K_grp, H_m,
                           d_out_grp.ptr);

        // Reference single-row EXL3 GEMV MoE pipeline.
        hipLaunchKernelGGL(Glm5NextMoeExl3InKernel, dim3((tk_grp * (H_m / 128) + 7) / 8), dim3(256), 0, nullptr,
                           d_x_grp.ptr, d_exps.ptr, d_ids_grp.ptr, T_grp, K_grp, H_m, d_xh_g.ptr, d_xh_u.ptr);
        hipLaunchKernelGGL(Glm5NextMoeExl3HalfGemvKernel, dim3(I_m / 128, tk_grp, 2), dim3(256),
                           size_t(A_h * 8) * sizeof(uint32_t), nullptr, d_exps.ptr, d_ids_grp.ptr, d_xh_g.ptr, d_xh_u.ptr,
                           d_pg_f.ptr, d_pu_f.ptr, H_m, I_m, 0, 1);
        hipLaunchKernelGGL(Glm5NextMoeOutSwiGluDownInKernel, dim3((tk_grp * (I_m / 128) + 7) / 8), dim3(256), 0, nullptr,
                           d_exps.ptr, d_ids_grp.ptr, d_pg_f.ptr, d_pu_f.ptr, T_grp, K_grp, I_m, 10.0f, d_xh_d.ptr, 1);
        hipLaunchKernelGGL(Glm5NextMoeExl3HalfGemvKernel, dim3(H_m / 128, tk_grp, 1), dim3(256),
                           size_t(A_i * 8) * sizeof(uint32_t), nullptr, d_exps.ptr, d_ids_grp.ptr, d_xh_d.ptr, d_xh_d.ptr,
                           d_pd_f.ptr, d_pd_f.ptr, I_m, H_m, 1, 1);
        hipLaunchKernelGGL(Glm5NextMoeDownOutCombineKernel, dim3((T_grp * (H_m / 128) + 7) / 8), dim3(256), 0, nullptr,
                           d_exps.ptr, d_ids_grp.ptr, d_wt_grp.ptr, d_pd_f.ptr, nullptr, T_grp, K_grp, H_m, d_out_ref.ptr, 1);
        HIP_CHECK(hipDeviceSynchronize());
        const auto hr_m = d_out_ref.ToHost();
        const auto hg_m = d_out_grp.ToHost();
        CheckParity("M1 MoeGroupedWmmaHalf RM=8 (live=2..8 + cnt=145, K=25&35) vs R=1",
                    MaxAbsDiff(hr_m, hg_m), 1.5e-2f);

        // M1: Dedup T=16 (n_tk=128, cnt in 9..16) == R=1 bit-exact!
        const int T_dd = 16, K_dd = 8, tk_dd = T_dd * K_dd;
        std::vector<int> h_ids_dd(tk_dd);
        // Counts across experts 0..9: {16, 15, 14, 13, 12, 11, 10, 9, 14, 14} = 128!
        const int dd_cnts[10] = {16, 15, 14, 13, 12, 11, 10, 9, 14, 14};
        int pos_dd = 0;
        for (int e = 0; e < 10; ++e) {
          for (int c = 0; c < dd_cnts[e]; ++c) h_ids_dd[pos_dd++] = e;
        }
        DevBuf<int> d_ids_dd(h_ids_dd), d_n_uniq(1);
        DevBuf<Glm5NextMoeDedupBucket> d_bkts(kGlm5NextMoeDedupMaxBuckets);
        DevBuf<float> d_pg_dd(size_t(tk_dd * I_m)), d_pu_dd(size_t(tk_dd * I_m));
        DevBuf<float> d_pg_r1(size_t(tk_dd * I_m)), d_pu_r1(size_t(tk_dd * I_m));
        hipLaunchKernelGGL(Glm5NextMoeExl3InKernel, dim3((tk_dd * (H_m / 128) + 7) / 8), dim3(256), 0, nullptr,
                           d_x_grp.ptr, d_exps.ptr, d_ids_dd.ptr, T_dd, K_dd, H_m, d_xh_g.ptr, d_xh_u.ptr);
        hipLaunchKernelGGL(Glm5NextMoeDedupSmallBatchKernel, dim3(1), dim3(256), 0, nullptr,
                           d_ids_dd.ptr, tk_dd, d_bkts.ptr, d_n_uniq.ptr);
        hipLaunchKernelGGL(Glm5NextMoeDedupHalfGemvKernel<8>, dim3(I_m / 128, tk_dd, 2), dim3(256),
                           ((A_h & 15) == 0) ? 0u : size_t(4 * A_h * 8) * sizeof(uint32_t), nullptr, d_exps.ptr,
                           d_bkts.ptr, d_n_uniq.ptr, d_xh_g.ptr, d_xh_u.ptr, d_pg_dd.ptr, d_pu_dd.ptr, H_m, I_m, 0, 1);
        hipLaunchKernelGGL(Glm5NextMoeExl3HalfGemvKernel, dim3(I_m / 128, tk_dd, 2), dim3(256),
                           size_t(A_h * 8) * sizeof(uint32_t), nullptr, d_exps.ptr, d_ids_dd.ptr, d_xh_g.ptr, d_xh_u.ptr,
                           d_pg_r1.ptr, d_pu_r1.ptr, H_m, I_m, 0, 1);
        HIP_CHECK(hipDeviceSynchronize());
        CheckParity("M1 MoeDedup T=16 (n_tk=128, cnt=9..16, dyn_lds=0) == R=1 bit-exact",
                    std::max(MaxAbsDiff(d_pg_r1.ToHost(), d_pg_dd.ToHost()),
                             MaxAbsDiff(d_pu_r1.ToHost(), d_pu_dd.ToHost())),
                    0.0f);

        // L2: Dedup Half dynamic-LDS fallback path when (span & 15) != 0 (H_odd=384 -> A_odd=24, 24 & 15 == 8).
        {
          const int H_odd = 384, I_odd = 128, A_odd = H_odd / 16, B_odd = I_odd / 16;
          const int T_odd = 4, K_odd = 2, tk_odd = T_odd * K_odd;
          std::vector<uint32_t> wg25(size_t(A_odd) * size_t(B_odd) * size_t(T25));
          std::vector<uint32_t> wu25(size_t(A_odd) * size_t(B_odd) * size_t(T25));
          std::vector<uint32_t> wg35(size_t(A_odd) * size_t(B_odd) * size_t(T35));
          std::vector<uint32_t> wu35(size_t(A_odd) * size_t(B_odd) * size_t(T35));
          for (auto& v : wg25) v = static_cast<uint32_t>(rng());
          for (auto& v : wu25) v = static_cast<uint32_t>(rng());
          for (auto& v : wg35) v = static_cast<uint32_t>(rng());
          for (auto& v : wu35) v = static_cast<uint32_t>(rng());
          auto mk_h = [&](int n) {
            auto f = RandVec(rng, size_t(n), 0.7f, 1.3f);
            std::vector<__half> hh(n);
            for (int i = 0; i < n; ++i) hh[i] = __float2half(f[i]);
            return hh;
          };
          DevBuf<uint32_t> d_wg25(wg25), d_wu25(wu25), d_wg35(wg35), d_wu35(wu35);
          DevBuf<__half> d_su_o(mk_h(H_odd)), d_sv_o(mk_h(I_odd));
          std::vector<Glm5NextDeviceExpert> h_exps_odd(2);
          h_exps_odd[0].gate = Glm5NextLinearRef{H_odd, I_odd, 25, d_wg25.ptr, d_su_o.ptr, d_sv_o.ptr, nullptr, nullptr};
          h_exps_odd[0].up = Glm5NextLinearRef{H_odd, I_odd, 25, d_wu25.ptr, d_su_o.ptr, d_sv_o.ptr, nullptr, nullptr};
          h_exps_odd[1].gate = Glm5NextLinearRef{H_odd, I_odd, 35, d_wg35.ptr, d_su_o.ptr, d_sv_o.ptr, nullptr, nullptr};
          h_exps_odd[1].up = Glm5NextLinearRef{H_odd, I_odd, 35, d_wu35.ptr, d_su_o.ptr, d_sv_o.ptr, nullptr, nullptr};
          DevBuf<Glm5NextDeviceExpert> d_exps_odd(h_exps_odd);
          const auto hx_odd = RandVec(rng, size_t(T_odd * H_odd), -0.35f, 0.35f);
          std::vector<int> h_ids_odd = {0, 1, 0, 1, 0, 1, 0, 1};
          DevBuf<float> d_x_odd(hx_odd), d_pg_od(size_t(tk_odd * I_odd)), d_pu_od(size_t(tk_odd * I_odd)),
              d_pg_or(size_t(tk_odd * I_odd)), d_pu_or(size_t(tk_odd * I_odd));
          DevBuf<__half> d_xhg_o(size_t(tk_odd * H_odd)), d_xhu_o(size_t(tk_odd * H_odd));
          DevBuf<int> d_ids_odd(h_ids_odd), d_nu_odd(1);
          DevBuf<Glm5NextMoeDedupBucket> d_bk_odd(kGlm5NextMoeDedupMaxBuckets);
          hipLaunchKernelGGL(Glm5NextMoeExl3InKernel, dim3((tk_odd * (H_odd / 128) + 7) / 8), dim3(256), 0, nullptr,
                             d_x_odd.ptr, d_exps_odd.ptr, d_ids_odd.ptr, T_odd, K_odd, H_odd, d_xhg_o.ptr, d_xhu_o.ptr);
          hipLaunchKernelGGL(Glm5NextMoeDedupSmallBatchKernel, dim3(1), dim3(256), 0, nullptr,
                             d_ids_odd.ptr, tk_odd, d_bk_odd.ptr, d_nu_odd.ptr);
          hipLaunchKernelGGL(Glm5NextMoeDedupHalfGemvKernel<8>, dim3(I_odd / 128, tk_odd, 2), dim3(256),
                             size_t(4 * A_odd * 8) * sizeof(uint32_t), nullptr, d_exps_odd.ptr, d_bk_odd.ptr,
                             d_nu_odd.ptr, d_xhg_o.ptr, d_xhu_o.ptr, d_pg_od.ptr, d_pu_od.ptr, H_odd, I_odd, 0, 1);
          hipLaunchKernelGGL(Glm5NextMoeExl3HalfGemvKernel, dim3(I_odd / 128, tk_odd, 2), dim3(256),
                             size_t(A_odd * 8) * sizeof(uint32_t), nullptr, d_exps_odd.ptr, d_ids_odd.ptr,
                             d_xhg_o.ptr, d_xhu_o.ptr, d_pg_or.ptr, d_pu_or.ptr, H_odd, I_odd, 0, 1);
          HIP_CHECK(hipDeviceSynchronize());
          CheckParity("L2 MoeDedupHalf (span=24, (span&15)!=0 dyn LDS) == R=1 bit-exact",
                      std::max(MaxAbsDiff(d_pg_or.ToHost(), d_pg_od.ToHost()),
                               MaxAbsDiff(d_pu_or.ToHost(), d_pu_od.ToHost())),
                      0.0f);
        }
      }

      // Single-pass F16 mHC prefill vs multi-pass F16 mHC prefill parity.
      const int Tm = 20, Mm = 4, Dm = 128, out_m = 2 * Mm + Mm * Mm;
      const auto sm = RandVec(rng, size_t(Tm * Mm * Dm), -0.5f, 0.5f);
      const auto wm = RandVec(rng, size_t(out_m * Mm * Dm), -0.2f, 0.2f);
      std::vector<__half> wm_h(wm.size());
      for (size_t i = 0; i < wm.size(); ++i) wm_h[i] = __float2half(wm[i]);
      DevBuf<float> d_sm(sm), d_p1(static_cast<size_t>(Tm * out_m)), d_r1(static_cast<size_t>(Tm)),
          d_p2(static_cast<size_t>(Tm * out_m)), d_r2(static_cast<size_t>(Tm));
      DevBuf<__half> d_wm(wm_h);
      hipLaunchKernelGGL(Glm5NextMhcProjectDotF16PrefillKernel, dim3(out_m + 1, (Tm + 15) / 16), dim3(256), 0, nullptr,
                         d_sm.ptr, d_wm.ptr, Tm, Mm, Dm, 1e-6f, d_p1.ptr, d_r1.ptr);
      hipLaunchKernelGGL(Glm5NextMhcDynamicCoeffsF16SinglePassKernel, dim3((Tm + 7) / 8), dim3(256), 0, nullptr, d_sm.ptr,
                         d_wm.ptr, Tm, Mm, Dm, 1e-6f, d_p2.ptr, d_r2.ptr);
      HIP_CHECK(hipDeviceSynchronize());
      CheckParity("mHC F16 Single-Pass Prefill dot vs Ref", MaxAbsDiff(d_p1.ToHost(), d_p2.ToHost()), 1.0e-5f);
      CheckParity("mHC F16 Single-Pass Prefill inv_rms vs Ref", MaxAbsDiff(d_r1.ToHost(), d_r2.ToHost()), 1.0e-6f);

      // Phase 8 parity tests:
      // 1. HalfGemmOutKernel<1> + Glm5NextExl3InPackedKernel (T=512 & non-mult-of-128 tail T=530, K=6) vs R=1.
      for (int Th : {512, 530}) {
        const int Ih = 256, Oh = 256, Osh = 384;
        const auto hx = RandVec(rng, size_t(Th * Ih), -0.35f, 0.35f);
        const auto hsu = RandVec(rng, size_t(Ih), 0.7f, 1.3f);
        const auto hsv = RandVec(rng, size_t(Oh), 0.7f, 1.3f);
        std::vector<__half> hsu_h(Ih), hsv_h(Oh);
        for (int i = 0; i < Ih; ++i) hsu_h[i] = __float2half(hsu[i]);
        for (int i = 0; i < Oh; ++i) hsv_h[i] = __float2half(hsv[i]);
        std::vector<uint32_t> htiles(size_t(Ih / 16) * size_t(Oh / 16) * 48u);
        for (size_t i = 0; i < htiles.size(); ++i) htiles[i] = rng();
        DevBuf<float> d_x(hx), d_out_h(size_t(Th * Osh)), d_out_r1(size_t(Th * Osh));
        DevBuf<__half> d_su(hsu_h), d_sv(hsv_h), d_xh(size_t(Th * Ih)), d_xhp(size_t(Th * Ih));
        DevBuf<__half> d_hcopy(size_t(Ih) * size_t(Oh));
        DevBuf<uint32_t> d_tiles(htiles);
        DevBuf<float> d_part(size_t(4) * size_t(Oh));
        DevBuf<unsigned> d_done(size_t(Oh / 128 + 2));
        HIP_CHECK(hipMemset(d_done.ptr, 0, size_t(Oh / 128 + 2) * sizeof(unsigned)));
        DevBuf<uint8_t> d_hdesc(4096u + 256u * 32u);

        Glm5NextLinearRef lin{};
        lin.in_dim = Ih;
        lin.out_dim = Oh;
        lin.k = 6;
        lin.tiles = d_tiles.ptr;
        lin.suh = d_su.ptr;
        lin.svh = d_sv.ptr;
        Glm5NextExl3Scratch sc{};
        sc.xh = d_xh.ptr;
        sc.xh_packed = d_xhp.ptr;
        sc.xh_packed_elems = size_t(Th * Ih);
        sc.half_copy = d_hcopy.ptr;
        sc.half_copy_elems = size_t(Ih) * size_t(Oh);
        sc.half_desc = d_hdesc.ptr;
        sc.half_desc_max_items = 256;
        sc.partial = d_part.ptr;
        sc.done = d_done.ptr;
        sc.partial_elems = size_t(4) * size_t(Oh);
        sc.max_io = size_t(Oh);
        sc.max_in_io = size_t(Ih);
        sc.exl3_r = Th;

        HIP_CHECK(hipMemset(d_out_h.ptr, 0, size_t(Th * Osh) * sizeof(float)));
        HIP_CHECK(hipMemset(d_out_r1.ptr, 0, size_t(Th * Osh) * sizeof(float)));
        LaunchGlm5NextLinear(lin, d_x.ptr, Th, Osh, d_out_h.ptr, sc, nullptr, /*exact_decode=*/false);
        for (int t = 0; t < Th; ++t) {
          LaunchGlm5NextLinear(lin, d_x.ptr + size_t(t) * Ih, 1, Osh, d_out_r1.ptr + size_t(t) * Osh, sc, nullptr,
                               /*exact_decode=*/true);
        }
        HIP_CHECK(hipDeviceSynchronize());
        CheckParity(Th == 512 ? "P8 HalfGemmOutKernel<1> + InPacked (T=512, K=6, stride=384) vs R=1"
                              : "P8 HalfGemmOutKernel<1> + InPacked (T=530 tail, K=6, stride=384) vs R=1",
                    MaxAbsDiff(d_out_r1.ToHost(), d_out_h.ToHost()), 2.5e-2f);
      }

      // 2. KDA 4-tok tiled ShortConv4 + L2Norm + Beta prefill + SaveState (T=1, T=2 ring-shift, T=19)
      //    cross-checked directly against unfused Glm5NextKdaShortConvPrefillKernel + Glm5NextKdaL2NormBetaKernel.
      for (int Tc : {1, 2, 19}) {
        const int nhc = 4, hdc = 128, kwc = nhc * hdc, ch = 3 * kwc;
        const auto h_qkv = RandVec(rng, size_t(Tc * ch), -0.5f, 0.5f);
        const auto h_cw = RandVec(rng, size_t(ch * 4), -0.2f, 0.2f);
        const auto h_st0 = RandVec(rng, size_t(ch * 3), -0.3f, 0.3f);
        const auto h_beta = RandVec(rng, size_t(Tc * nhc), -1.0f, 1.0f);
        DevBuf<float> d_qkv(h_qkv), d_cw(h_cw), d_st_f(h_st0), d_st_u(h_st0);
        DevBuf<float> d_bf(h_beta), d_bu(h_beta), d_conv_u(size_t(Tc * ch));
        DevBuf<float> d_qf(size_t(Tc * kwc)), d_kf(size_t(Tc * kwc)), d_vf(size_t(Tc * kwc));
        DevBuf<float> d_qu(size_t(Tc * kwc)), d_ku(size_t(Tc * kwc)), d_vu(size_t(Tc * kwc));
        hipLaunchKernelGGL(Glm5NextKdaShortConv4L2NormBetaPrefillKernel, dim3(nhc, (Tc + 15) / 16), dim3(128), 0, nullptr,
                           d_qkv.ptr, d_cw.ptr, d_st_f.ptr, d_bf.ptr, Tc, nhc, hdc, 1e-6f, d_qf.ptr, d_kf.ptr,
                           d_vf.ptr, d_bf.ptr);
        hipLaunchKernelGGL(Glm5NextKdaShortConv4SaveStateKernel<false>, dim3((ch + 255) / 256), dim3(256), 0, nullptr,
                           d_qkv.ptr, Tc, ch, d_st_f.ptr);
        hipLaunchKernelGGL(Glm5NextKdaShortConvPrefillKernel, dim3((ch + 255) / 256), dim3(256), 0, nullptr,
                           d_qkv.ptr, d_cw.ptr, nullptr, Tc, ch, 4, 1, d_st_u.ptr, d_conv_u.ptr);
        hipLaunchKernelGGL(Glm5NextKdaL2NormBetaKernel, dim3(Tc * nhc), dim3(128), 0, nullptr,
                           d_conv_u.ptr, d_bu.ptr, Tc, nhc, hdc, 1e-6f, d_qu.ptr, d_ku.ptr, d_vu.ptr, d_bu.ptr);
        HIP_CHECK(hipDeviceSynchronize());
        const float qkv_err = std::max({MaxAbsDiff(d_qu.ToHost(), d_qf.ToHost()),
                                        MaxAbsDiff(d_ku.ToHost(), d_kf.ToHost()),
                                        MaxAbsDiff(d_vu.ToHost(), d_vf.ToHost()),
                                        MaxAbsDiff(d_bu.ToHost(), d_bf.ToHost())});
        const char* lbl = (Tc == 1) ? "P8 KDA ShortConv4+L2Norm+Beta (T=1) vs GPU unfused"
                        : (Tc == 2) ? "P8 KDA ShortConv4+L2Norm+Beta (T=2) vs GPU unfused"
                                    : "P8 KDA ShortConv4+L2Norm+Beta (T=19) vs GPU unfused";
        const char* slbl = (Tc == 1) ? "P8 KDA ShortConv4 SaveState (T=1 ring-shift) == unfused"
                         : (Tc == 2) ? "P8 KDA ShortConv4 SaveState (T=2 ring-shift) == unfused"
                                     : "P8 KDA ShortConv4 SaveState (T=19) == unfused";
        CheckParity(lbl, qkv_err, 1.0e-5f);
        CheckParity(slbl, MaxAbsDiff(d_st_u.ToHost(), d_st_f.ToHost()), 0.0f);
      }

      // 3. KDA WyWmma fused GateNorm + L2-resident lg_local (T=70, T=19 < BT; o_norm_per_head=1 & 0)
      //    cross-checked directly against unfused WyWmma + Glm5NextKdaGateNormKernel.
      for (int Twy : {70, 19}) {
        for (int on_per_h : {1, 0}) {
          const int nhw = 4, hdw = 128, kww = nhw * hdw;
          const auto hq = RandVec(rng, size_t(Twy * kww), -0.3f, 0.3f);
          const auto hk = RandVec(rng, size_t(Twy * kww), -0.3f, 0.3f);
          const auto hv = RandVec(rng, size_t(Twy * kww), -0.3f, 0.3f);
          const auto hld = RandVec(rng, size_t(Twy * kww), -1.5f, -0.05f);
          const auto hbt = RandVec(rng, size_t(Twy * nhw), 0.05f, 0.3f);
          const auto hg = RandVec(rng, size_t(Twy * kww), -0.5f, 0.5f);
          const auto hon = RandVec(rng, size_t(on_per_h ? hdw : kww), 0.7f, 1.3f);
          std::vector<uint16_t> hst0(size_t(nhw * hdw * hdw), 0u);
          DevBuf<float> dq(hq), dk(hk), dv(hv), dld(hld), dbt(hbt), dg(hg), don(hon);
          DevBuf<float> dwslg(size_t(Twy * kww)), dout_f(size_t(Twy * kww)), dout_u(size_t(Twy * kww));
          DevBuf<uint16_t> dst_f(hst0), dst_u(hst0);
          const float sc_wy = 1.0f / std::sqrt(float(hdw));
          hipLaunchKernelGGL(Glm5NextKdaPrefillWyWmmaBf16Kernel, dim3(nhw), dim3(256), 0, nullptr,
                             dq.ptr, dk.ptr, dv.ptr, dld.ptr, dbt.ptr, Twy, nhw, sc_wy, dwslg.ptr, dst_f.ptr,
                             dout_f.ptr, dg.ptr, don.ptr, on_per_h, 1e-6f);
          hipLaunchKernelGGL(Glm5NextKdaPrefillWyWmmaBf16Kernel, dim3(nhw), dim3(256), 0, nullptr,
                             dq.ptr, dk.ptr, dv.ptr, dld.ptr, dbt.ptr, Twy, nhw, sc_wy, dwslg.ptr, dst_u.ptr,
                             dout_u.ptr);
          hipLaunchKernelGGL(Glm5NextKdaGateNormKernel, dim3(Twy * nhw), dim3(128), 0, nullptr,
                             dout_u.ptr, dg.ptr, don.ptr, Twy, nhw, hdw, on_per_h, 1e-6f);
          HIP_CHECK(hipDeviceSynchronize());
          char gbuf[96];
          std::snprintf(gbuf, sizeof(gbuf), "P8 KDA WyWmma fused GateNorm (T=%d, per_head=%d) vs GPU GateNorm",
                        Twy, on_per_h);
          CheckParity(gbuf, MaxAbsDiff(dout_u.ToHost(), dout_f.ToHost()), 1.0e-5f);
          const auto sf = dst_f.ToHost(), su = dst_u.ToHost();
          float st_diff = 0.0f;
          for (size_t i = 0; i < sf.size(); ++i) {
            if (sf[i] != su[i]) st_diff = 1.0f;
          }
          std::snprintf(gbuf, sizeof(gbuf), "P8 KDA WyWmma fused state bit-exact (T=%d, per_head=%d)",
                        Twy, on_per_h);
          CheckParity(gbuf, st_diff, 0.0f);
        }
      }

      // 4. KDA FbGbLogDecayF16Batch16: both aligned (rank=64, dt_bias_per_head=0) and non-mult-of-4
      //    (frb=18, grb=19, dt_bias_per_head=1), for lb=-5.0 & lb=0.0 == 4-tok bit-exact.
      struct FbGbCase { int frb; int grb; int dt_per_head; };
      for (const FbGbCase& c : std::vector<FbGbCase>{{64, 64, 0}, {18, 19, 1}}) {
        for (float lb : {-5.0f, 0.0f}) {
          const int Tb = 19, nhb = 4, hdb = 32, kwb = nhb * hdb;
          const auto hfb = RandVec(rng, size_t(kwb * c.frb), -0.3f, 0.3f);
          const auto hgb = RandVec(rng, size_t(kwb * c.grb), -0.3f, 0.3f);
          std::vector<__half> hfb_h(hfb.size()), hgb_h(hgb.size());
          for (size_t i = 0; i < hfb.size(); ++i) hfb_h[i] = __float2half(hfb[i]);
          for (size_t i = 0; i < hgb.size(); ++i) hgb_h[i] = __float2half(hgb[i]);
          const auto hfa = RandVec(rng, size_t(Tb * c.frb), -0.5f, 0.5f);
          const auto hga = RandVec(rng, size_t(Tb * c.grb), -0.5f, 0.5f);
          const auto hal = RandVec(rng, size_t(nhb), -1.0f, 0.5f);
          const auto hdt = RandVec(rng, size_t(c.dt_per_head ? nhb : kwb), -0.5f, 0.5f);
          DevBuf<__half> dfb(hfb_h), dgb(hgb_h);
          DevBuf<float> dfa(hfa), dga(hga), dal(hal), ddt(hdt);
          DevBuf<float> dld16(size_t(Tb * kwb)), dg16(size_t(Tb * kwb)), dld4(size_t(Tb * kwb)), dg4(size_t(Tb * kwb));
          hipLaunchKernelGGL(Glm5NextKdaFbGbLogDecayF16Batch16Kernel, dim3((2 * kwb + 7) / 8, (Tb + 15) / 16), dim3(256),
                             0, nullptr, dfb.ptr, dfa.ptr, dgb.ptr, dga.ptr, dal.ptr, ddt.ptr, Tb, c.frb, c.grb, nhb, hdb,
                             c.dt_per_head, lb, dld16.ptr, dg16.ptr);
          hipLaunchKernelGGL(Glm5NextKdaFbGbLogDecayF16Kernel, dim3((2 * kwb + 7) / 8, (Tb + 3) / 4), dim3(256),
                             0, nullptr, dfb.ptr, dfa.ptr, dgb.ptr, dga.ptr, dal.ptr, ddt.ptr, Tb, c.frb, c.grb, nhb, hdb,
                             c.dt_per_head, lb, dld4.ptr, dg4.ptr);
          HIP_CHECK(hipDeviceSynchronize());
          char bbuf[112];
          std::snprintf(bbuf, sizeof(bbuf),
                        "P8 KDA FbGbLogDecay Batch16 (fr=%d, gr=%d, dth=%d, lb=%.0f) == 4-tok",
                        c.frb, c.grb, c.dt_per_head, lb);
          CheckParity(bbuf,
                      std::max(MaxAbsDiff(dld4.ToHost(), dld16.ToHost()), MaxAbsDiff(dg4.ToHost(), dg16.ToHost())), 0.0f);
        }
      }

      // 5. Glm5NextMhcCollapseMeanKernel (m=4, d=128, T=19) vs Glm5NextMhcPreMixKernel (1/4 weights).
      {
        const int Tc = 19, Mc = 4, Dc = 128;
        const auto hs = RandVec(rng, size_t(Tc * Mc * Dc), -1.0f, 1.0f);
        std::vector<float> hw(size_t(Tc * Mc), 0.25f);
        DevBuf<float> ds(hs), dw(hw), do1(size_t(Tc * Dc)), do2(size_t(Tc * Dc));
        hipLaunchKernelGGL(Glm5NextMhcCollapseMeanKernel, dim3(Tc), dim3(256), 0, nullptr, ds.ptr, Tc, Mc, Dc, do1.ptr);
        hipLaunchKernelGGL(Glm5NextMhcPreMixKernel, dim3(Tc), dim3(256), 0, nullptr, ds.ptr, dw.ptr, Tc, Mc, Dc, do2.ptr);
        HIP_CHECK(hipDeviceSynchronize());
        CheckParity("P8 mHC CollapseMean (m=4, T=19) vs PreMix(1/4)", MaxAbsDiff(do2.ToHost(), do1.ToHost()), 1.0e-6f);
      }

      // 6. M1+L1: Dedicated CaptureMtpOnly / RestoreMtpOnly parity test (unshared MTP indexer + untouched trunk
      //    KDA/MLA + Restore() defensive throw after CaptureMtpOnly()).
      {
        Glm5NextGeometry g = kGlm5NextFlash;
        g.hidden_size = 128;
        g.num_hidden_layers = 2;
        g.first_k_dense_replace = 1;
        g.intermediate_size = 256;
        g.kda_num_heads = 2;
        g.kda_head_dim = 32;
        g.kda_short_conv_kernel = 4;
        g.num_attention_heads = 4;
        g.num_key_value_heads = 4;
        g.q_lora_rank = 64;
        g.kv_lora_rank = 64;
        g.qk_head_dim = 32;
        g.qk_nope_head_dim = 32;
        g.qk_rope_head_dim = 0;
        g.v_head_dim = 32;
        g.index_n_heads = 2;
        g.index_head_dim = 16;
        g.index_kpool = 4;
        g.index_topk = 8;
        g.index_share_for_mtp_iteration = false;
        g.num_nextn_predict_layers = 1;
        Glm5NextConfig c_rb{};
        c_rb.geom = g;
        c_rb.layer_types = {LayerKind::kLinearKda, LayerKind::kMlaDsa};
        c_rb.mlp_layer_types = {MlpKind::kDense, MlpKind::kSparseMoe};

        Glm5NextDeviceState st_rb(c_rb, 16);
        Glm5NextKdaRollbackBuffer rb(c_rb, 3);
        st_rb.pos = 5;
        st_rb.mtp_warmed_pos = 4;

        const size_t n_conv = size_t(3 * 3 * g.KdaProjWidth());
        const size_t n_kda_s = size_t(g.kda_num_heads * g.kda_head_dim * g.kda_head_dim);
        const size_t n_tail = size_t(g.index_kpool * g.index_head_dim);
        const size_t n_pool = size_t(4 * g.index_head_dim);
        const size_t n_hid = size_t(g.hidden_size);

        const auto conv_0 = RandVec(rng, n_conv, -1.0f, 1.0f);
        const auto conv_1 = RandVec(rng, n_conv, 2.0f, 3.0f);
        std::vector<uint16_t> s_0(n_kda_s, 0x3C00u), s_1(n_kda_s, 0x4200u);
        const auto mla_tk0 = RandVec(rng, n_tail, -1.0f, 1.0f), mla_tk1 = RandVec(rng, n_tail, 2.0f, 3.0f);
        const auto mla_tg0 = RandVec(rng, n_tail, -1.0f, 1.0f), mla_tg1 = RandVec(rng, n_tail, 2.0f, 3.0f);
        std::vector<uint16_t> mla_p0(n_pool, 0x3F80u), mla_p1(n_pool, 0x4400u);
        const auto mtp_tk0 = RandVec(rng, n_tail, -0.5f, 0.5f), mtp_tk1 = RandVec(rng, n_tail, 5.0f, 6.0f);
        const auto mtp_tg0 = RandVec(rng, n_tail, -0.5f, 0.5f), mtp_tg1 = RandVec(rng, n_tail, 5.0f, 6.0f);
        std::vector<uint16_t> mtp_p0(n_pool, 0x3E80u), mtp_p1(n_pool, 0x4600u);
        const auto hid0 = RandVec(rng, n_hid, -0.8f, 0.8f), hid1 = RandVec(rng, n_hid, 4.0f, 5.0f);

        HIP_CHECK(hipMemcpy(st_rb.kda[0].conv_state, conv_0.data(), n_conv * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.kda[0].recurrent_state_bf16, s_0.data(), n_kda_s * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.mla[1].idx_tail_k, mla_tk0.data(), n_tail * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.mla[1].idx_tail_gate, mla_tg0.data(), n_tail * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.mla[1].idx_kpool_bf16, mla_p0.data(), n_pool * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.mtp_mla[0].idx_tail_k, mtp_tk0.data(), n_tail * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.mtp_mla[0].idx_tail_gate, mtp_tg0.data(), n_tail * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.mtp_mla[0].idx_kpool_bf16, mtp_p0.data(), n_pool * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.last_hidden, hid0.data(), n_hid * sizeof(float), hipMemcpyHostToDevice));

        rb.CaptureMtpOnly(st_rb);
        HIP_CHECK(hipDeviceSynchronize());

        // L1: Restore() must throw std::logic_error when only CaptureMtpOnly() was called!
        bool threw = false;
        try {
          rb.Restore(st_rb);
        } catch (const std::logic_error&) {
          threw = true;
        }
        CheckParity("L1 Rollback Restore() throws after CaptureMtpOnly()", threw ? 0.0f : 1.0f, 0.0f);

        // Mutate trunk KDA, trunk MLA, MTP indexer, last_hidden, pos, and mtp_warmed_pos.
        st_rb.pos = 9;
        st_rb.mtp_warmed_pos = 8;
        HIP_CHECK(hipMemcpy(st_rb.kda[0].conv_state, conv_1.data(), n_conv * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.kda[0].recurrent_state_bf16, s_1.data(), n_kda_s * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.mla[1].idx_tail_k, mla_tk1.data(), n_tail * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.mla[1].idx_tail_gate, mla_tg1.data(), n_tail * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.mla[1].idx_kpool_bf16, mla_p1.data(), n_pool * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.mtp_mla[0].idx_tail_k, mtp_tk1.data(), n_tail * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.mtp_mla[0].idx_tail_gate, mtp_tg1.data(), n_tail * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.mtp_mla[0].idx_kpool_bf16, mtp_p1.data(), n_pool * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(st_rb.last_hidden, hid1.data(), n_hid * sizeof(float), hipMemcpyHostToDevice));

        rb.RestoreMtpOnly(st_rb);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> got_conv(n_conv), got_mla_tk(n_tail), got_mla_tg(n_tail), got_mtp_tk(n_tail),
            got_mtp_tg(n_tail), got_hid(n_hid);
        std::vector<uint16_t> got_s(n_kda_s), got_mla_p(n_pool), got_mtp_p(n_pool);
        HIP_CHECK(hipMemcpy(got_conv.data(), st_rb.kda[0].conv_state, n_conv * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_s.data(), st_rb.kda[0].recurrent_state_bf16, n_kda_s * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_mla_tk.data(), st_rb.mla[1].idx_tail_k, n_tail * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_mla_tg.data(), st_rb.mla[1].idx_tail_gate, n_tail * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_mla_p.data(), st_rb.mla[1].idx_kpool_bf16, n_pool * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_mtp_tk.data(), st_rb.mtp_mla[0].idx_tail_k, n_tail * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_mtp_tg.data(), st_rb.mtp_mla[0].idx_tail_gate, n_tail * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_mtp_p.data(), st_rb.mtp_mla[0].idx_kpool_bf16, n_pool * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_hid.data(), st_rb.last_hidden, n_hid * sizeof(float), hipMemcpyDeviceToHost));

        // MTP state & metadata must be restored cleanly to pre-capture values.
        const bool meta_ok = (st_rb.pos == 5 && st_rb.mtp_warmed_pos == 4);
        // Positions 4..7 can only write block 1. Block 0 is final and blocks 2..3 are out of range.
        auto expected_pool = mtp_p1;
        std::copy_n(mtp_p0.begin() + g.index_head_dim, g.index_head_dim, expected_pool.begin() + g.index_head_dim);
        const bool mtp_pool_ok = got_mtp_p == expected_pool;
        const float mtp_err = std::max({MaxAbsDiff(mtp_tk0, got_mtp_tk),
                                        MaxAbsDiff(mtp_tg0, got_mtp_tg),
                                        MaxAbsDiff(hid0, got_hid),
                                        (meta_ok && mtp_pool_ok) ? 0.0f : 1.0f});
        CheckParity("M1 CaptureMtpOnly/RestoreMtpOnly restores MTP + metadata", mtp_err, 0.0f);

        // Trunk KDA and trunk MLA must remain at their mutated values (100% untouched!).
        bool trunk_bits_ok = (got_s == s_1 && got_mla_p == mla_p1);
        const float trunk_err = std::max({MaxAbsDiff(conv_1, got_conv),
                                          MaxAbsDiff(mla_tk1, got_mla_tk),
                                          MaxAbsDiff(mla_tg1, got_mla_tg),
                                          trunk_bits_ok ? 0.0f : 1.0f});
        CheckParity("M1 CaptureMtpOnly/RestoreMtpOnly leaves trunk KDA/MLA untouched", trunk_err, 0.0f);
        TestVerifyKpoolRollback(c_rb);
        TestPagedKpoolRollback(c_rb);
      }
    }
  }
}

// Plan 1 (`perf/glm5-decode-turbo`) dedicated GPU parity tests:
//   1. 256-thread LDS-bitset Glm5NextMoeDedupSmallBatchKernel (E=288, n_tk=0, duplicates, >16 clamp).
//   2. MLA Fast Decode B=5..16 (Glm5NextMlaAbsorbedDecodeFastBatchKernel<8/16> + 256-entry FP8 LDS LUT) == B=1 bit-exact.
//   3. Split-head KDA decode (Glm5NextKdaDecodeSplitHalf(Batch)Bf16Kernel + GateNorm) == fused GateNorm bit-exact
//      including final BF16 recurrent state AND snap0/snap1/snap2 verify snapshots.
//   4. Glm5NextArgmaxRowsKernel (tie-break, NaN/+Inf/all -Inf -> -1, exact top-1 softmax prob).
//   5. Glm5NextWriteTokensKernel (n=1, 16, 32).
//   6. K=6 WMMA threshold rem=8, 12, 15, 16 (`exact_decode=false`) vs R=1.
static void TestPlan1DecodeTurboParity(std::mt19937& rng) {
  // 1. 256-thread LDS-bitset MoE dedup across E=288, empty n_tk=0, duplicates, and cnt > 16 overflow split.
  {
    auto verify_dedup = [](const char* label, const std::vector<int>& h_ids, bool check_overflow_clamp = false) {
      const int n_tk = static_cast<int>(h_ids.size());
      DevBuf<int> d_ids(h_ids.empty() ? std::vector<int>{0} : h_ids), d_nu(1);
      DevBuf<Glm5NextMoeDedupBucket> d_bkts(kGlm5NextMoeDedupMaxBuckets);
      hipLaunchKernelGGL(Glm5NextMoeDedupSmallBatchKernel, dim3(1), dim3(256), 0, nullptr,
                         d_ids.ptr, n_tk, d_bkts.ptr, d_nu.ptr);
      HIP_CHECK(hipDeviceSynchronize());
      const int got_nu = d_nu.ToHost()[0];
      const auto got_bkts = d_bkts.ToHost();

      // Reconstruct exact set of (expert, tk_idx) pairs and verify no duplicates / valid expert & cnt <= 16.
      std::vector<int> seen(static_cast<size_t>(n_tk), 0);
      std::vector<int> per_exp_expected(kMoeMaxExperts, 0);
      for (int r = 0; r < n_tk; ++r) {
        if (h_ids[static_cast<size_t>(r)] >= 0 && h_ids[static_cast<size_t>(r)] < kMoeMaxExperts) {
          ++per_exp_expected[static_cast<size_t>(h_ids[static_cast<size_t>(r)])];
        }
      }
      int expected_rows = 0;
      for (int c : per_exp_expected) expected_rows += std::min(c, kGlm5NextMoeDedupMaxTokens);
      bool ok = (got_nu >= 0 && got_nu <= kGlm5NextMoeDedupMaxBuckets);
      int total_rows = 0;
      for (int bi = 0; bi < got_nu && ok; ++bi) {
        const auto& b = got_bkts[static_cast<size_t>(bi)];
        if (b.cnt <= 0 || b.cnt > kGlm5NextMoeDedupMaxTokens || b.e < 0 || b.e >= kMoeMaxExperts) {
          ok = false;
          break;
        }
        if (b.cnt != std::min(per_exp_expected[static_cast<size_t>(b.e)], kGlm5NextMoeDedupMaxTokens)) {
          ok = false;
          break;
        }
        for (int c = 0; c < b.cnt; ++c) {
          const int r = b.tk_idx[c];
          if (r < 0 || r >= n_tk || h_ids[static_cast<size_t>(r)] != b.e || seen[static_cast<size_t>(r)] != 0) {
            ok = false;
            break;
          }
          seen[static_cast<size_t>(r)] = 1;
          ++total_rows;
        }
      }
      if (!check_overflow_clamp) {
        for (int r = 0; r < n_tk; ++r) {
          if (h_ids[static_cast<size_t>(r)] >= 0 && h_ids[static_cast<size_t>(r)] < kMoeMaxExperts && !seen[static_cast<size_t>(r)]) {
            ok = false;
          }
        }
      }
      if (total_rows != expected_rows) ok = false;
      CheckParity(label, ok ? 0.0f : 1.0f, 0.0f);
    };

    verify_dedup("P1 MoeDedup 256-thread empty n_tk=0", {});
    {
      std::vector<int> ids(128);
      for (int i = 0; i < 128; ++i) ids[static_cast<size_t>(i)] = (i * 17) % 288;
      verify_dedup("P1 MoeDedup 256-thread E=288 n_tk=128 scattered", ids);
    }
    {
      // Exercise cnt=16 exact fill AND cnt=20 (>16 safe clamp) on E=288.
      std::vector<int> ids;
      for (int i = 0; i < 20; ++i) ids.push_back(287);
      for (int i = 0; i < 16; ++i) ids.push_back(0);
      for (int i = 0; i < 19; ++i) ids.push_back(143);
      for (int i = 0; i < 73; ++i) ids.push_back((i * 7 + 5) % 287);
      verify_dedup("P1 MoeDedup 256-thread E=288 cnt=16 & cnt=20 clamp", ids, /*check_overflow_clamp=*/true);
    }
  }

  // 2. MLA Fast Batch Decode B=5, 8 (<8>) and B=9, 12, 16 (<16>) + 256-entry FP8 LDS LUT == B=1 bit-exact!
  {
    const int nh = 8, Dq = 256, Dv = 256, R = 512, T_seq = 24, topk = 12;
    const auto Q = RandVec(rng, size_t(T_seq * nh * Dq), -0.3f, 0.3f);
    const auto Ckv = RandVec(rng, size_t(T_seq * R), -0.4f, 0.4f);
    const auto Wuk_f = RandVec(rng, size_t(nh * Dq * R), -0.15f, 0.15f);
    const auto Wuv_f = RandVec(rng, size_t(nh * Dv * R), -0.15f, 0.15f);
    std::vector<__half> Wuk_h(Wuk_f.size()), Wuv_h(Wuv_f.size());
    for (size_t i = 0; i < Wuk_f.size(); ++i) Wuk_h[i] = __float2half(Wuk_f[i]);
    for (size_t i = 0; i < Wuv_f.size(); ++i) Wuv_h[i] = __float2half(Wuv_f[i]);
    std::vector<uint8_t> kv_fp8(static_cast<size_t>(T_seq * R));
    std::vector<float> kv_sc(static_cast<size_t>(T_seq), 0.0f);
    for (int t = 0; t < T_seq; ++t) {
      QuantizeLatentKvFp8(Ckv.data() + size_t(t) * R, R, kv_fp8.data() + size_t(t) * R, &kv_sc[size_t(t)]);
    }
    DevBuf<float> d_q(Q), d_ksc(kv_sc), d_scratch(size_t(16) * nh * R);
    DevBuf<__half> d_wuk(Wuk_h), d_wuv(Wuv_h);
    DevBuf<uint8_t> d_kv(kv_fp8);

    // Precompute B=1 reference for all 16 tail positions (dense + sparse).
    const int bpos0 = T_seq - 16;
    std::vector<int> h_sel(size_t(16 * topk));
    std::vector<int> h_nsel(16, topk);
    for (int q = 0; q < 16; ++q) {
      for (int i = 0; i < topk; ++i) h_sel[size_t(q) * topk + i] = (bpos0 + q - topk + 1 + i) % T_seq;
    }
    DevBuf<int> d_sel(h_sel), d_nsel(h_nsel);
    DevBuf<float> d_ref_dense(size_t(16 * nh * Dv)), d_ref_sparse(size_t(16 * nh * Dv));
    for (int q = 0; q < 16; ++q) {
      Glm5NextMlaDecodeBatchArgs b1d{}, b1s{};
      b1d.kv_fp8[0] = d_kv.ptr;
      b1d.kv_scale[0] = d_ksc.ptr;
      b1d.fixed_n_sel[0] = bpos0 + q + 1;
      b1s.kv_fp8[0] = d_kv.ptr;
      b1s.kv_scale[0] = d_ksc.ptr;
      b1s.sel[0] = d_sel.ptr + size_t(q) * topk;
      b1s.n_sel_dev[0] = d_nsel.ptr + q;
      hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<1>, dim3(nh), dim3(256), 0, nullptr,
                         d_q.ptr + size_t(bpos0 + q) * nh * Dq, d_wuk.ptr, d_wuv.ptr, b1d, nh, Dq, Dv,
                         d_ref_dense.ptr + size_t(q) * nh * Dv);
      hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<1>, dim3(nh), dim3(256), 0, nullptr,
                         d_q.ptr + size_t(bpos0 + q) * nh * Dq, d_wuk.ptr, d_wuv.ptr, b1s, nh, Dq, Dv,
                         d_ref_sparse.ptr + size_t(q) * nh * Dv);
    }
    HIP_CHECK(hipDeviceSynchronize());
    const auto h_ref_d = d_ref_dense.ToHost();
    const auto h_ref_s = d_ref_sparse.ToHost();

    for (int B_act : {5, 8, 9, 12, 16}) {
      Glm5NextMlaDecodeBatchArgs bd{}, bs{};
      for (int q = 0; q < B_act; ++q) {
        bd.kv_fp8[q] = d_kv.ptr;
        bd.kv_scale[q] = d_ksc.ptr;
        bd.fixed_n_sel[q] = bpos0 + q + 1;
        bs.kv_fp8[q] = d_kv.ptr;
        bs.kv_scale[q] = d_ksc.ptr;
        bs.sel[q] = d_sel.ptr + size_t(q) * topk;
        bs.n_sel_dev[q] = d_nsel.ptr + q;
      }
      DevBuf<float> d_out_d(size_t(B_act * nh * Dv)), d_out_s(size_t(B_act * nh * Dv));
      detail::LaunchMlaFastDispatch(d_q.ptr + size_t(bpos0) * nh * Dq, d_wuk.ptr, d_wuv.ptr, bd, B_act, nh, Dq, Dv,
                                    d_scratch.ptr, d_out_d.ptr, nullptr);
      detail::LaunchMlaFastDispatch(d_q.ptr + size_t(bpos0) * nh * Dq, d_wuk.ptr, d_wuv.ptr, bs, B_act, nh, Dq, Dv,
                                    d_scratch.ptr, d_out_s.ptr, nullptr);
      HIP_CHECK(hipDeviceSynchronize());
      std::vector<float> rd_sub(h_ref_d.begin(), h_ref_d.begin() + size_t(B_act * nh * Dv));
      std::vector<float> rs_sub(h_ref_s.begin(), h_ref_s.begin() + size_t(B_act * nh * Dv));
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "P1 MLA FastBatch B=%d dense+sparse == B=1 bit-exact", B_act);
      CheckParity(lbl, std::max(MaxAbsDiff(rd_sub, d_out_d.ToHost()), MaxAbsDiff(rs_sub, d_out_s.ToHost())), 0.0f);
    }
  }

  // 3. Split-head KDA decode (Single T=1, T=4 + Multi-slot Batch B=4) == Glm5NextKdaDecodeGateNormBf16Kernel bit-exact!
  {
    const int nh = 4, hd = 128, kw = nh * hd;
    const float sc_kda = 1.0f / std::sqrt(float(hd));
    const auto h_on = RandVec(rng, size_t(hd), 0.7f, 1.3f);
    DevBuf<float> d_on(h_on);

    for (int Tk : {1, 4}) {
      const auto hq = RandVec(rng, size_t(Tk * kw), -0.35f, 0.35f);
      const auto hk = RandVec(rng, size_t(Tk * kw), -0.35f, 0.35f);
      const auto hv = RandVec(rng, size_t(Tk * kw), -0.35f, 0.35f);
      const auto hld = RandVec(rng, size_t(Tk * kw), -1.5f, -0.05f);
      const auto hbt = RandVec(rng, size_t(Tk * nh), 0.05f, 0.35f);
      const auto hg = RandVec(rng, size_t(Tk * kw), -0.5f, 0.5f);
      std::vector<uint16_t> hst0(size_t(nh * hd * hd));
      for (size_t i = 0; i < hst0.size(); ++i) {
        float f = 0.05f * std::sin(float(i) * 0.017f);
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        hst0[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
      }
      DevBuf<float> dq(hq), dk(hk), dv(hv), dld(hld), dbt(hbt), dg(hg);
      DevBuf<float> dout_ref(size_t(Tk * kw)), dout_sp(size_t(Tk * kw));
      DevBuf<uint16_t> dst_ref(hst0), dst_sp(hst0);
      const size_t vec_st_p = Align256(size_t(kw) * sizeof(float));
      const size_t beta_st_p = Align256(size_t(nh) * sizeof(float));
      const size_t step_st_p = 3u * vec_st_p + beta_st_p;
      std::vector<uint8_t> z_rp_p(size_t(std::max(1, Tk - 2)) * step_st_p, 0u);
      DevBuf<uint16_t> dsnap_r0(hst0.size()), dsnap_s0(hst0.size());
      DevBuf<uint8_t> dreplay_r(z_rp_p), dreplay_s(z_rp_p);

      hipLaunchKernelGGL(Glm5NextKdaDecodeGateNormBf16Kernel, dim3(nh), dim3(128), 0, nullptr,
                         dq.ptr, dk.ptr, dv.ptr, dld.ptr, dbt.ptr, dg.ptr, d_on.ptr, Tk, nh, hd, 1, sc_kda, 1e-6f,
                         dst_ref.ptr, dout_ref.ptr, Tk > 1 ? dsnap_r0.ptr : nullptr,
                         Tk > 2 ? dreplay_r.ptr : nullptr, step_st_p, vec_st_p);
      hipLaunchKernelGGL(Glm5NextKdaDecodeSplitHalfBf16Kernel, dim3(2 * nh), dim3(64), 0, nullptr,
                         dq.ptr, dk.ptr, dv.ptr, dld.ptr, dbt.ptr, Tk, nh, sc_kda, dst_sp.ptr, dout_sp.ptr,
                         Tk > 1 ? dsnap_s0.ptr : nullptr, Tk > 2 ? dreplay_s.ptr : nullptr, step_st_p, vec_st_p);
      hipLaunchKernelGGL(Glm5NextKdaGateNormKernel, dim3(Tk * nh), dim3(128), 0, nullptr,
                         dout_sp.ptr, dg.ptr, d_on.ptr, Tk, nh, hd, 1, 1e-6f);
      HIP_CHECK(hipDeviceSynchronize());

      bool bits_ok = (dst_ref.ToHost() == dst_sp.ToHost());
      if (Tk > 1) bits_ok = bits_ok && (dsnap_r0.ToHost() == dsnap_s0.ToHost());
      if (Tk > 2) bits_ok = bits_ok && (dreplay_r.ToHost() == dreplay_s.ToHost());
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "P1 KDA SplitHalf (T=%d) + GateNorm & snaps == Fused bit-exact", Tk);
      CheckParity(lbl, std::max(MaxAbsDiff(dout_ref.ToHost(), dout_sp.ToHost()), bits_ok ? 0.0f : 1.0f), 0.0f);
    }

    // Batched multi-slot B=4 (mixed slot lengths 1, 2, 3, 4 -> T_tot = 10).
    {
      const int B = 4, T_tot = 10;
      const int offs[4] = {0, 1, 3, 6};
      const int tcs[4] = {1, 2, 3, 4};
      const auto hq = RandVec(rng, size_t(T_tot * kw), -0.35f, 0.35f);
      const auto hk = RandVec(rng, size_t(T_tot * kw), -0.35f, 0.35f);
      const auto hv = RandVec(rng, size_t(T_tot * kw), -0.35f, 0.35f);
      const auto hld = RandVec(rng, size_t(T_tot * kw), -1.5f, -0.05f);
      const auto hbt = RandVec(rng, size_t(T_tot * nh), 0.05f, 0.35f);
      const auto hg = RandVec(rng, size_t(T_tot * kw), -0.5f, 0.5f);
      std::vector<uint16_t> hst0(size_t(nh * hd * hd), 0x3C00u);
      DevBuf<float> dq(hq), dk(hk), dv(hv), dld(hld), dbt(hbt), dg(hg);
      DevBuf<float> dout_ref(size_t(T_tot * kw)), dout_sp(size_t(T_tot * kw));
      std::vector<std::unique_ptr<DevBuf<uint16_t>>> st_r, st_s;
      Glm5NextKdaBatchSlotArgs ar{}, as{};
      for (int b = 0; b < B; ++b) {
        st_r.push_back(std::make_unique<DevBuf<uint16_t>>(hst0));
        st_s.push_back(std::make_unique<DevBuf<uint16_t>>(hst0));
        ar.state_bf16[b] = st_r[b]->ptr;
        as.state_bf16[b] = st_s[b]->ptr;
        ar.off[b] = as.off[b] = offs[b];
        ar.tc[b] = as.tc[b] = tcs[b];
      }
      hipLaunchKernelGGL(Glm5NextKdaDecodeGateNormBatchBf16Kernel, dim3(nh, B), dim3(128), 0, nullptr,
                         dq.ptr, dk.ptr, dv.ptr, dld.ptr, dbt.ptr, dg.ptr, d_on.ptr, ar, B, nh, hd, 1, sc_kda, 1e-6f,
                         dout_ref.ptr);
      hipLaunchKernelGGL(Glm5NextKdaDecodeSplitHalfBatchBf16Kernel, dim3(2 * nh, B), dim3(64), 0, nullptr,
                         dq.ptr, dk.ptr, dv.ptr, dld.ptr, dbt.ptr, as, B, nh, sc_kda, dout_sp.ptr);
      hipLaunchKernelGGL(Glm5NextKdaGateNormKernel, dim3(T_tot * nh), dim3(128), 0, nullptr,
                         dout_sp.ptr, dg.ptr, d_on.ptr, T_tot, nh, hd, 1, 1e-6f);
      HIP_CHECK(hipDeviceSynchronize());
      bool bits_ok = true;
      for (int b = 0; b < B; ++b) bits_ok = bits_ok && (st_r[b]->ToHost() == st_s[b]->ToHost());
      CheckParity("P1 KDA SplitHalfBatch (B=4, T_tot=10) == FusedBatch bit-exact",
                  std::max(MaxAbsDiff(dout_ref.ToHost(), dout_sp.ToHost()), bits_ok ? 0.0f : 1.0f), 0.0f);
    }
  }

  // 4. Glm5NextArgmaxRowsKernel: tie-break smallest index, NaN/+Inf/all -Inf -> -1, exact top-1 softmax prob.
  {
    const int B = 5, V = 520;
    std::vector<float> h_log(size_t(B * V), -2.0f);
    // Row 0: tie at index 17 and 311 -> must pick 17, exact softmax prob.
    h_log[0 * V + 17] = 3.5f;
    h_log[0 * V + 311] = 3.5f;
    // Row 1: unique peak at 519.
    for (int i = 0; i < V; ++i) h_log[1 * V + i] = -1.0f + 0.005f * float(i);
    // Row 2: contains NaN -> must return -1 and prob 0.0f.
    h_log[2 * V + 100] = 5.0f;
    h_log[2 * V + 400] = std::numeric_limits<float>::quiet_NaN();
    // Row 3: contains +Inf -> must return -1 and prob 0.0f.
    h_log[3 * V + 200] = std::numeric_limits<float>::infinity();
    // Row 4: all -Inf -> must return -1 and prob 0.0f.
    for (int i = 0; i < V; ++i) h_log[4 * V + i] = -std::numeric_limits<float>::infinity();

    DevBuf<float> d_log(h_log), d_prob(B);
    DevBuf<int> d_id(B);
    hipLaunchKernelGGL(Glm5NextArgmaxRowsKernel, dim3(B), dim3(256), 0, nullptr, d_log.ptr, B, V, d_id.ptr, d_prob.ptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto ids = d_id.ToHost();
    const auto probs = d_prob.ToHost();
    auto cpu_top_prob = [&](int row, float max_v) {
      double z = 0.0;
      for (int i = 0; i < V; ++i) z += std::exp(double(h_log[size_t(row) * V + i] - max_v));
      return float(1.0 / z);
    };
    const bool ids_ok = (ids[0] == 17 && ids[1] == 519 && ids[2] == -1 && ids[3] == -1 && ids[4] == -1);
    const float p_err = std::max({std::fabs(probs[0] - cpu_top_prob(0, 3.5f)),
                                  std::fabs(probs[1] - cpu_top_prob(1, h_log[1 * V + 519])),
                                  std::fabs(probs[2]), std::fabs(probs[3]), std::fabs(probs[4])});
    CheckParity("P1 ArgmaxRows tie-break + NaN/+Inf/-Inf + softmax prob",
                std::max(ids_ok ? 0.0f : 1.0f, p_err), 1.0e-5f);

    // Rows that start at any float offset, and vocabularies with a scalar tail.
    for (int small : {1, 3, 5, 6, 7, 1023, 1025, 1030}) {
      constexpr int kRows = 4;
      std::vector<float> h(size_t(kRows) * small);
      for (size_t i = 0; i < h.size(); ++i) h[i] = -float((i * 7919u) % 1031u);
      std::vector<int> expected(kRows);
      for (int r = 0; r < kRows; ++r) {
        expected[size_t(r)] = (r * 5 + small - 1) % small;
        h[size_t(r) * small + expected[size_t(r)]] = 1.0f + float(r);
      }
      DevBuf<float> d_small(h);
      DevBuf<int> d_small_id(kRows);
      hipLaunchKernelGGL(Glm5NextArgmaxRowsKernel, dim3(kRows), dim3(256), 0, nullptr, d_small.ptr, kRows, small,
                         d_small_id.ptr, nullptr);
      HIP_CHECK(hipDeviceSynchronize());
      CheckParity("ArgmaxRows small and unaligned rows", d_small_id.ToHost() == expected ? 0.0f : 1.0f, 0.0f);
    }

    // Every wave must read the row maximum, not the partial sum of a faster wave.
    {
      constexpr int kRows = 8192, kSmall = 256;
      DevBuf<float> d_flat(std::vector<float>(size_t(kRows) * kSmall, 0.0f)), d_flat_prob(kRows);
      DevBuf<int> d_flat_id(kRows);
      hipLaunchKernelGGL(Glm5NextArgmaxRowsKernel, dim3(kRows), dim3(256), 0, nullptr, d_flat.ptr, kRows, kSmall,
                         d_flat_id.ptr, d_flat_prob.ptr);
      HIP_CHECK(hipDeviceSynchronize());
      CheckParity("ArgmaxRows equal logits", d_flat_prob.ToHost() == std::vector<float>(kRows, 1.0f / kSmall) ? 0.0f : 1.0f,
                  0.0f);
    }
  }

  // 5. Glm5NextWriteTokensKernel (n=1, 16, 32).
  {
    DevBuf<int> d_tok(32);
    for (int n : {1, 16, 32}) {
      std::vector<int> h_in(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) h_in[static_cast<size_t>(i)] = 1000 + i * 13;
      detail::WriteTokensAsync(d_tok.ptr, h_in.data(), n, nullptr);
      HIP_CHECK(hipDeviceSynchronize());
      const auto got = d_tok.ToHost();
      bool ok = true;
      for (int i = 0; i < n; ++i) {
        if (got[static_cast<size_t>(i)] != h_in[static_cast<size_t>(i)]) ok = false;
      }
      char lbl[64];
      std::snprintf(lbl, sizeof(lbl), "P1 WriteTokensAsync n=%d bit-exact", n);
      CheckParity(lbl, ok ? 0.0f : 1.0f, 0.0f);
    }
  }

  // 6. Zero-barrier L0-cached StreamGemv<8/12/16> (rem=8, 12, 15, 16) + FusedGemv<3> (rem=3) == R=1 bit-exact!
  {
    const int I = 256, O = 256;
    const auto hsu = RandVec(rng, size_t(I), 0.7f, 1.3f);
    const auto hsv = RandVec(rng, size_t(O), 0.7f, 1.3f);
    std::vector<__half> hsu_h(I), hsv_h(O);
    for (int i = 0; i < I; ++i) hsu_h[i] = __float2half(hsu[i]);
    for (int i = 0; i < O; ++i) hsv_h[i] = __float2half(hsv[i]);
    std::vector<uint32_t> htiles(size_t(I / 16) * size_t(O / 16) * 48u);
    for (auto& v : htiles) v = rng();
    DevBuf<__half> d_su(hsu_h), d_sv(hsv_h), d_xh(size_t(16 * I));
    DevBuf<uint32_t> d_tiles(htiles);
    DevBuf<float> d_part(size_t(64 * O));
    DevBuf<unsigned> d_done(size_t(O / 128 + 2));
    HIP_CHECK(hipMemset(d_done.ptr, 0, size_t(O / 128 + 2) * sizeof(unsigned)));

    Glm5NextLinearRef lin{};
    lin.in_dim = I;
    lin.out_dim = O;
    lin.k = 6;
    lin.tiles = d_tiles.ptr;
    lin.suh = d_su.ptr;
    lin.svh = d_sv.ptr;
    Glm5NextExl3Scratch sc{};
    sc.xh = d_xh.ptr;
    sc.partial = d_part.ptr;
    sc.done = d_done.ptr;
    sc.partial_elems = size_t(64 * O);
    sc.max_io = size_t(O);
    sc.max_in_io = size_t(I);
    sc.exl3_r = 16;

    for (int rem : {3, 8, 12, 15, 16}) {
      const auto hx = RandVec(rng, size_t(rem * I), -0.35f, 0.35f);
      DevBuf<float> d_x(hx), d_out(size_t(rem * O)), d_ref(size_t(rem * O));
      LaunchGlm5NextLinear(lin, d_x.ptr, rem, O, d_out.ptr, sc, nullptr, /*exact_decode=*/true);
      for (int t = 0; t < rem; ++t) {
        LaunchGlm5NextLinear(lin, d_x.ptr + size_t(t) * I, 1, O, d_ref.ptr + size_t(t) * O, sc, nullptr,
                             /*exact_decode=*/true);
      }
      HIP_CHECK(hipDeviceSynchronize());
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "P1 K=6 Bit-exact FusedGemv<3>/ZeroBarrierStream rem=%d == R=1", rem);
      CheckParity(lbl, MaxAbsDiff(d_ref.ToHost(), d_out.ToHost()), 0.0f);
    }
  }
  // Plan 2 + Plan 3A + Plan 3B Prefill Turbo unit parity checks:
  //   1. Plan 2: Glm5NextMoeGroupedWmmaHalf8W128Kernel (8-wave RM=1..8, same-K & mixed K=25/35, live=1..8, cnt=145)
  //      vs single-row EXL3 GEMV reference, K=6 PrefillK6Pipeline == PrefillK6Out128W4 bit-exact (0.0f), and KdaFgaBProjWmmaF16.
  //   2. Plan 3A: Glm5NextMhcPostResUpdateFusedKernel == PostResUpdateKernel bit-exact (0.0f), clamped FP16 mHC
  //      stream pipeline parity, streams_f32_rows workspace sizing, and BF16/FP16 KDA prefill parity vs FP32 WY!
  //   3. Plan 3B: Glm5NextDsaScoreBlocksWmmaBf16BatchedKernel<8> vs BatchBf16 reference across qb=1,7,17,64!
  {
    // 1a. Plan 2 half-K (K=25, K=35, mixed 25/35, live=1..8, cnt=145) Half8W128 parity vs EXL3 GEMV reference.
    const int H_m = 256, I_m = 256, E_m = 12;
    const int A_h = H_m / 16, B_i = I_m / 16;
    const int T25 = crucible::TileDwords(25), T35 = crucible::TileDwords(35);
    std::vector<uint32_t> t_gu25(size_t(B_i) * A_h * T25), t_gu35(size_t(B_i) * A_h * T35);
    std::vector<uint32_t> t_u25(size_t(B_i) * A_h * T25), t_u35(size_t(B_i) * A_h * T35);
    std::vector<uint32_t> t_g4(size_t(B_i) * A_h * 32u), t_u6(size_t(B_i) * A_h * 48u);
    for (auto& w : t_gu25) w = static_cast<uint32_t>(rng());
    for (auto& w : t_gu35) w = static_cast<uint32_t>(rng());
    for (auto& w : t_u25) w = static_cast<uint32_t>(rng());
    for (auto& w : t_u35) w = static_cast<uint32_t>(rng());
    for (auto& w : t_g4) w = static_cast<uint32_t>(rng());
    for (auto& w : t_u6) w = static_cast<uint32_t>(rng());
    std::vector<__half> sh_h(H_m), sh_hu(H_m), sh_i(I_m), sh_iu(I_m), sh_id(I_m);
    for (int i = 0; i < H_m; ++i) {
      sh_h[i] = __float2half(0.11f + 0.04f * float(i & 7) / 7.0f);
      sh_hu[i] = __float2half(0.13f + 0.03f * float((i + 3) & 7) / 7.0f);
    }
    for (int i = 0; i < I_m; ++i) {
      sh_i[i] = __float2half(0.12f + 0.04f * float(i & 7) / 7.0f);
      sh_iu[i] = __float2half(0.10f + 0.05f * float((i + 5) & 7) / 7.0f);
      sh_id[i] = __float2half(0.14f + 0.03f * float((i + 2) & 7) / 7.0f);
    }
    DevBuf<uint32_t> d_gu25(t_gu25), d_gu35(t_gu35), d_u25(t_u25), d_u35(t_u35), d_g4(t_g4), d_u6(t_u6);
    DevBuf<__half> d_sh_h(sh_h), d_sh_hu(sh_hu), d_sh_i(sh_i), d_sh_iu(sh_iu), d_sh_id(sh_id);

    std::vector<Glm5NextDeviceExpert> h_exps(E_m);
    for (int e = 0; e < E_m; ++e) {
      if (e < 8) {
        const bool is35 = (e & 1) != 0;
        const int lk = is35 ? 35 : 25;
        h_exps[e].gate = Glm5NextLinearRef{H_m, I_m, lk, is35 ? d_gu35.ptr : d_gu25.ptr, d_sh_h.ptr, d_sh_i.ptr, nullptr, nullptr};
        h_exps[e].up = Glm5NextLinearRef{H_m, I_m, lk, is35 ? d_u35.ptr : d_u25.ptr, d_sh_hu.ptr, d_sh_iu.ptr, nullptr, nullptr};
      } else if (e == 8 || e == 9) {
        // Mixed half-K: (25, 35) and (35, 25) -> exercises Half8W128Kernel across mixed gate/up half-K experts.
        const bool g35 = (e == 9);
        h_exps[e].gate = Glm5NextLinearRef{H_m, I_m, g35 ? 35 : 25, g35 ? d_gu35.ptr : d_gu25.ptr, d_sh_h.ptr, d_sh_i.ptr, nullptr, nullptr};
        h_exps[e].up = Glm5NextLinearRef{H_m, I_m, g35 ? 25 : 35, g35 ? d_u25.ptr : d_u35.ptr, d_sh_hu.ptr, d_sh_iu.ptr, nullptr, nullptr};
      } else {
        // Integer-K experts (K=4 gate, K=6 up) -> exercises Glm5NextMoeGroupedWmmaIntKernel alongside Half8W128.
        h_exps[e].gate = Glm5NextLinearRef{H_m, I_m, 4, d_g4.ptr, d_sh_h.ptr, d_sh_i.ptr, nullptr, nullptr};
        h_exps[e].up = Glm5NextLinearRef{H_m, I_m, 6, d_u6.ptr, d_sh_hu.ptr, d_sh_iu.ptr, nullptr, nullptr};
      }
      h_exps[e].down = Glm5NextLinearRef{I_m, H_m, 25, d_gu25.ptr, d_sh_id.ptr, d_sh_h.ptr, nullptr, nullptr};
    }
    DevBuf<Glm5NextDeviceExpert> d_exps(h_exps);

    // Counts cover live=1 (11), 2 (20), 3 (39), 4 (64), 5 (71), 6 (88), 7 (104), cnt=145 (128+17), mixed(30,75), int(42,71)
    // Total = 11+20+39+64+71+88+104+145+30+75+42+71 = 760 = 95 tokens x K=8!
    const int target_cnts[12] = {11, 20, 39, 64, 71, 88, 104, 145, 30, 75, 42, 71};
    const int T_g = 95, K_g = 8, tk_g = T_g * K_g;
    std::vector<int> h_ids;
    h_ids.reserve(tk_g);
    for (int e = 0; e < E_m; ++e) {
      for (int c = 0; c < target_cnts[e]; ++c) h_ids.push_back(e);
    }
    const auto h_x = RandVec(rng, size_t(T_g * H_m), -0.4f, 0.4f);
    DevBuf<int> d_ids(h_ids), d_tok_row(tk_g), d_exp_row(tk_g), d_row_tk(tk_g);
    DevBuf<int> d_tcnts(6 + 2 * kMoeMaxExperts);
    const int cap_b = 512;
    DevBuf<Glm5NextMoeWmmaTask> d_tasks(6 * cap_b);
    DevBuf<float> d_x(h_x);
    DevBuf<__half> d_xh_g(size_t(tk_g * H_m)), d_xh_u(size_t(tk_g * H_m));
    DevBuf<__half> d_pg_h(size_t(tk_g * I_m)), d_pu_h(size_t(tk_g * I_m));
    HIP_CHECK(hipMemset(d_pg_h.ptr, 0, size_t(tk_g * I_m) * sizeof(__half)));
    HIP_CHECK(hipMemset(d_pu_h.ptr, 0, size_t(tk_g * I_m) * sizeof(__half)));

    // Build 256-row split lo/hi tasks and run coalesced GroupedIn + Half4W64 + Half8W128 + IntKernel!
    hipLaunchKernelGGL(Glm5NextMoeBuildGroupedTasksKernel, dim3(1), dim3(256), 0, nullptr, d_ids.ptr, d_exps.ptr,
                       T_g, K_g, E_m, H_m, I_m, cap_b, d_tok_row.ptr, d_exp_row.ptr, d_row_tk.ptr, d_tasks.ptr,
                       d_tcnts.ptr);
    const int* d_es = d_tcnts.ptr + 6;
    const int* d_ec = d_tcnts.ptr + 6 + kMoeMaxExperts;
    hipLaunchKernelGGL(Glm5NextMoeGroupedInKernel, dim3(H_m / 128, (tk_g + 7) / 8), dim3(256), 0, nullptr,
                       d_x.ptr, d_exps.ptr, d_tok_row.ptr, d_exp_row.ptr, d_es, d_ec, tk_g, H_m, d_xh_g.ptr, d_xh_u.ptr);
    const int max_gu = (E_m + tk_g / 256) * (I_m / 128);
    hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf4W64Kernel, dim3(max_gu), dim3(128), 0, nullptr,
                       d_exps.ptr, d_tasks.ptr, d_tcnts.ptr, d_xh_g.ptr, d_pg_h.ptr, H_m, I_m, 0);
    hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf8W128Kernel, dim3(max_gu), dim3(256), 0, nullptr,
                       d_exps.ptr, d_tasks.ptr + cap_b, d_tcnts.ptr + 1, d_xh_g.ptr, d_pg_h.ptr, H_m, I_m, 0);
    hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaIntKernel, dim3(max_gu), dim3(128), 0, nullptr,
                       d_exps.ptr, d_tasks.ptr + 2 * cap_b, d_tcnts.ptr + 2, d_xh_g.ptr, d_pg_h.ptr, H_m, I_m, 0);
    HIP_CHECK(hipDeviceSynchronize());

    // Reference: exact single-row LaunchGlm5NextLinear(exact_decode=true) for each grouped row!
    DevBuf<__half> d_ref_xh(static_cast<size_t>(H_m));
    DevBuf<float> d_ref_part(static_cast<size_t>(4 * I_m)), d_ref_out(static_cast<size_t>(I_m));
    DevBuf<unsigned> d_ref_done(static_cast<size_t>(I_m / 128));
    HIP_CHECK(hipMemset(d_ref_done.ptr, 0, size_t(I_m / 128) * sizeof(unsigned)));
    Glm5NextExl3Scratch sc_ref{};
    sc_ref.max_io = size_t(I_m);
    sc_ref.max_in_io = size_t(H_m);
    sc_ref.partial_elems = size_t(4 * I_m);
    sc_ref.exl3_r = 1;
    sc_ref.xh = d_ref_xh.ptr;
    sc_ref.partial = d_ref_part.ptr;
    sc_ref.done = d_ref_done.ptr;
    const auto h_tok_row = d_tok_row.ToHost();
    const auto h_exp_row = d_exp_row.ToHost();
    const auto hpg_4w = d_pg_h.ToHost();
    float max_grouped_diff = 0.0f;
    for (int r = 0; r < tk_g; ++r) {
      const int t_r = h_tok_row[r];
      const int e_r = h_exp_row[r];
      LaunchGlm5NextLinear(h_exps[e_r].gate, d_x.ptr + size_t(t_r) * H_m, 1, I_m, d_ref_out.ptr, sc_ref, nullptr,
                           /*exact_decode=*/true);
      HIP_CHECK(hipDeviceSynchronize());
      const auto hr = d_ref_out.ToHost();
      for (int c = 0; c < I_m; ++c) {
        max_grouped_diff = std::max(max_grouped_diff, std::fabs(hr[c] - __half2float(hpg_4w[size_t(r) * I_m + c])));
      }
    }
    CheckParity("P2 8-wave Half8W128 + IntKernel vs exact GEMV (live=1..8, cnt=145)", max_grouped_diff, 1.5e-2f);

    // 1b. K=6 PrefillK6Pipeline == 4-wave NB=2 RM=8 PrefillK6Out128W4 bit-exact (M = 160 -> 128 + 32 tail)!
    const int M_k6 = 160;
    const auto hx_k6 = RandVec(rng, size_t(M_k6 * H_m), -0.4f, 0.4f);
    DevBuf<float> dx_k6(hx_k6), dy_k6_ref(size_t(M_k6 * I_m)), dy_k6_128(size_t(M_k6 * I_m));
    DevBuf<__half> dxh_k6(size_t(M_k6 * H_m));
    hipLaunchKernelGGL(Glm5NextExl3InPackedKernel, dim3((M_k6 * (H_m / 128) + 7) / 8), dim3(256), 0, nullptr,
                       dx_k6.ptr, d_sh_h.ptr, dxh_k6.ptr, M_k6, H_m);
    hipLaunchKernelGGL((Glm5NextExl3PrefillK6PipelineKernel<64, false>), dim3((M_k6 + 63) / 64, I_m / 128), dim3(256), 0, nullptr,
                       d_u6.ptr, dxh_k6.ptr, d_sh_i.ptr, nullptr, dy_k6_ref.ptr, H_m, I_m, I_m, M_k6);
    hipLaunchKernelGGL(Glm5NextExl3PrefillK6Out128W4Kernel<false>, dim3((M_k6 + 127) / 128, I_m / 128), dim3(128), 0, nullptr,
                       d_u6.ptr, dxh_k6.ptr, d_sh_i.ptr, nullptr, dy_k6_128.ptr, H_m, I_m, I_m, M_k6);
    HIP_CHECK(hipDeviceSynchronize());
    CheckParity("P2 K=6 PrefillK6Pipeline == PrefillK6Out128W4 bit-exact",
                MaxAbsDiff(dy_k6_ref.ToHost(), dy_k6_128.ToHost()), 0.0f);

    // 1c. Fused 1-pass KdaFgaBProjWmmaF16 == 3x Glm5NextLinearF16WmmaKernel bit-exact!
    const int T_f = 48, nh_f = 64, fr_f = 128, gr_f = 128;
    const auto hx_f = RandVec(rng, size_t(T_f * H_m), -0.5f, 0.5f);
    const auto hwb = RandVec(rng, size_t(nh_f * H_m), -0.2f, 0.2f);
    const auto hwfa = RandVec(rng, size_t(fr_f * H_m), -0.2f, 0.2f);
    const auto hwga = RandVec(rng, size_t(gr_f * H_m), -0.2f, 0.2f);
    std::vector<__half> hwb_h(hwb.size()), hwfa_h(hwfa.size()), hwga_h(hwga.size());
    for (size_t i = 0; i < hwb.size(); ++i) hwb_h[i] = __float2half_rn(hwb[i]);
    for (size_t i = 0; i < hwfa.size(); ++i) hwfa_h[i] = __float2half_rn(hwfa[i]);
    for (size_t i = 0; i < hwga.size(); ++i) hwga_h[i] = __float2half_rn(hwga[i]);
    DevBuf<float> dx_f(hx_f), db_r(size_t(T_f * nh_f)), dfa_r(size_t(T_f * fr_f)), dga_r(size_t(T_f * gr_f));
    DevBuf<float> db_f(size_t(T_f * nh_f)), dfa_f(size_t(T_f * fr_f)), dga_f(size_t(T_f * gr_f));
    DevBuf<__half> dwb(hwb_h), dwfa(hwfa_h), dwga(hwga_h);
    hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, dim3((nh_f + 127) / 128, (T_f + 63) / 64), dim3(256), 0, nullptr,
                       dwb.ptr, dx_f.ptr, T_f, nh_f, H_m, db_r.ptr);
    hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, dim3((fr_f + 127) / 128, (T_f + 63) / 64), dim3(256), 0, nullptr,
                       dwfa.ptr, dx_f.ptr, T_f, fr_f, H_m, dfa_r.ptr);
    hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, dim3((gr_f + 127) / 128, (T_f + 63) / 64), dim3(256), 0, nullptr,
                       dwga.ptr, dx_f.ptr, T_f, gr_f, H_m, dga_r.ptr);
    hipLaunchKernelGGL(Glm5NextKdaFgaBProjWmmaF16Kernel, dim3((T_f + 31) / 32), dim3(256), 0, nullptr,
                       dwb.ptr, dwfa.ptr, dwga.ptr, dx_f.ptr, T_f, H_m, nh_f, fr_f, gr_f, db_f.ptr, dfa_f.ptr, dga_f.ptr);
    HIP_CHECK(hipDeviceSynchronize());
    const float max_fga = std::max({MaxAbsDiff(db_r.ToHost(), db_f.ToHost()),
                                    MaxAbsDiff(dfa_r.ToHost(), dfa_f.ToHost()),
                                    MaxAbsDiff(dga_r.ToHost(), dga_f.ToHost())});
    CheckParity("P3A KdaFgaBProjWmmaF16 == 3x LinearF16Wmma bit-exact", max_fga, 0.0f);
  }

  {
    // 2a. Plan 3A: Glm5NextMhcPostResUpdateFusedKernel == PostResUpdateKernel bit-exact (0.0f) + FP16 streams parity & clamp!
    const int T_m = 32, M_m = 4, D_m = 256, out_d = 24;
    const auto h_st = RandVec(rng, size_t(T_m * M_m * D_m), -2.0f, 2.0f);
    const auto h_sub = RandVec(rng, size_t(T_m * D_m), -1.5f, 1.5f);
    const auto h_hr = RandVec(rng, size_t(T_m * M_m * M_m), 0.05f, 0.45f);
    const auto h_hp = RandVec(rng, size_t(T_m * M_m), 0.1f, 1.8f);
    const auto h_fn = RandVec(rng, size_t(out_d * M_m * D_m), -0.1f, 0.1f);
    const auto h_sc = std::vector<float>{0.5f, 0.5f, 0.5f};
    const auto h_bs = RandVec(rng, size_t(out_d), -0.2f, 0.2f);
    const auto h_nw = RandVec(rng, size_t(D_m), 0.7f, 1.3f);
    std::vector<__half> h_fn_f16(h_fn.size()), h_st_f16(h_st.size());
    for (size_t i = 0; i < h_fn.size(); ++i) h_fn_f16[i] = __float2half_rn(h_fn[i]);
    for (size_t i = 0; i < h_st.size(); ++i) h_st_f16[i] = __float2half_rn(h_st[i]);

    DevBuf<float> d_st(h_st), d_sub(h_sub), d_hr(h_hr), d_hp(h_hp), d_sc(h_sc), d_bs(h_bs), d_nw(h_nw);
    DevBuf<__half> d_fn_f16(h_fn_f16), d_st_f16(h_st_f16), d_out_f16(h_st.size());
    DevBuf<float> d_out_ref(h_st.size()), d_out_fus(h_st.size());
    hipLaunchKernelGGL(Glm5NextMhcPostResUpdateKernel, dim3(T_m * M_m), dim3(256), 0, nullptr,
                       d_st.ptr, d_sub.ptr, d_hr.ptr, d_hp.ptr, T_m, M_m, D_m, d_out_ref.ptr);
    hipLaunchKernelGGL(Glm5NextMhcPostResUpdateFusedKernel, dim3(T_m), dim3(256), 0, nullptr,
                       d_st.ptr, d_sub.ptr, d_hr.ptr, d_hp.ptr, T_m, D_m, d_out_fus.ptr);
    hipLaunchKernelGGL(Glm5NextMhcPostResUpdateFusedStreamsF16Kernel, dim3(T_m), dim3(256), 0, nullptr,
                       d_st_f16.ptr, d_sub.ptr, d_hr.ptr, d_hp.ptr, T_m, D_m, d_out_f16.ptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto href = d_out_ref.ToHost();
    const auto hfus = d_out_fus.ToHost();
    const auto hf16 = d_out_f16.ToHost();
    CheckParity("P3A MhcPostResUpdateFused == PostResUpdate bit-exact", MaxAbsDiff(href, hfus), 0.0f);
    float max_f16 = 0.0f;
    for (size_t i = 0; i < href.size(); ++i) max_f16 = std::max(max_f16, std::fabs(href[i] - __half2float(hf16[i])));
    CheckParity("P3A MhcPostResUpdateFusedStreamsF16 vs FP32", max_f16, 1.5e-2f);

    // FP16-stream DynamicCoeffs + SinkhornPreMixNorm + CollapseMean parity vs FP32.
    DevBuf<float> d_p32(size_t(T_m * out_d)), d_p16(size_t(T_m * out_d));
    DevBuf<float> d_r32(T_m), d_r16(T_m), d_hpre32(T_m * M_m), d_hpre16(T_m * M_m);
    DevBuf<float> d_hpost32(T_m * M_m), d_hpost16(T_m * M_m), d_hres32(T_m * 16), d_hres16(T_m * 16);
    DevBuf<float> d_sn32(T_m * D_m), d_sn16(T_m * D_m), d_col32(T_m * D_m), d_col16(T_m * D_m);
    hipLaunchKernelGGL(Glm5NextMhcDynamicCoeffsF16SinglePassKernel, dim3((T_m + 7) / 8), dim3(256), 0, nullptr,
                       d_st.ptr, d_fn_f16.ptr, T_m, M_m, D_m, 1e-5f, d_p32.ptr, d_r32.ptr);
    hipLaunchKernelGGL(Glm5NextMhcSinkhornPreMixNormKernel, dim3(T_m), dim3(256), 0, nullptr,
                       d_st.ptr, d_p32.ptr, d_r32.ptr, d_sc.ptr, d_bs.ptr, d_nw.ptr, T_m, M_m, D_m, 1, 20, 1e-6f, 1e-5f,
                       d_hpre32.ptr, d_hpost32.ptr, d_hres32.ptr, d_sn32.ptr);
    hipLaunchKernelGGL(Glm5NextMhcCollapseMeanKernel, dim3(T_m), dim3(256), 0, nullptr, d_st.ptr, T_m, M_m, D_m, d_col32.ptr);

    hipLaunchKernelGGL(Glm5NextMhcDynamicCoeffsF16SinglePassStreamsF16Kernel, dim3((T_m + 15) / 16), dim3(256), 0, nullptr,
                       d_st_f16.ptr, d_fn_f16.ptr, T_m, M_m, D_m, 1e-5f, d_p16.ptr, d_r16.ptr);
    hipLaunchKernelGGL(Glm5NextMhcSinkhornPreMixNormStreamsF16Kernel, dim3(T_m), dim3(256), 0, nullptr,
                       d_st_f16.ptr, d_p16.ptr, d_r16.ptr, d_sc.ptr, d_bs.ptr, d_nw.ptr, T_m, D_m, 20, 1e-6f, 1e-5f,
                       d_hpre16.ptr, d_hpost16.ptr, d_hres16.ptr, d_sn16.ptr);
    hipLaunchKernelGGL(Glm5NextMhcCollapseMeanStreamsF16Kernel, dim3(T_m), dim3(256), 0, nullptr, d_st_f16.ptr, T_m, D_m, d_col16.ptr);
    HIP_CHECK(hipDeviceSynchronize());
    CheckParity("P3A MhcSinkhornPreMixNormStreamsF16 vs FP32", MaxAbsDiff(d_sn32.ToHost(), d_sn16.ToHost()), 5e-3f);
    CheckParity("P3A MhcCollapseMeanStreamsF16 vs FP32", MaxAbsDiff(d_col32.ToHost(), d_col16.ToHost()), 5e-3f);

    // 2b. Plan 3A: BF16 kda_qkv_conv + FP16 kda_g WY prefill parity vs FP32 WY prefill.
    const int Tk = 48, nhk = 4, hdk = 128, kwk = nhk * hdk;
    const auto hqkv = RandVec(rng, size_t(Tk * 3 * kwk), -0.5f, 0.5f);
    const auto hcw = RandVec(rng, size_t(3 * kwk * 4), -0.4f, 0.4f);
    const auto hcs = RandVec(rng, size_t(3 * 3 * kwk), -0.3f, 0.3f);
    const auto hbr = RandVec(rng, size_t(Tk * nhk), -1.0f, 1.0f);
    const auto hld = RandVec(rng, size_t(Tk * kwk), -2.0f, -0.05f);
    const auto hg_f = RandVec(rng, size_t(Tk * kwk), -3.0f, 3.0f);
    const auto hon = RandVec(rng, size_t(hdk), 0.7f, 1.3f);
    std::vector<__half> hg_h(hg_f.size());
    for (size_t i = 0; i < hg_f.size(); ++i) hg_h[i] = __float2half_rn(crucible::ClampFp16Range(hg_f[i]));
    DevBuf<float> dqkv(hqkv), dcw(hcw), dcs(hcs), dbr(hbr), dld(hld), dg_f(hg_f), don(hon);
    DevBuf<__half> dg_h(hg_h);
    DevBuf<float> dq32(Tk * kwk), dk32(Tk * kwk), dv32(Tk * kwk), db32(Tk * nhk), db16(Tk * nhk);
    DevBuf<uint16_t> dq16(Tk * kwk), dk16(Tk * kwk), dv16(Tk * kwk);
    DevBuf<float> dlg(Tk * kwk), dout32(Tk * kwk), dout16(Tk * kwk);
    std::vector<uint16_t> hs0(size_t(nhk * hdk * hdk), 0u);
    DevBuf<uint16_t> ds32(hs0), ds16(hs0);
    DevBuf<__half> dy16_f16(Tk * kwk);
    hipLaunchKernelGGL(Glm5NextKdaShortConv4L2NormBetaPrefillKernel, dim3(nhk, (Tk + 15) / 16), dim3(128), 0, nullptr,
                       dqkv.ptr, dcw.ptr, dcs.ptr, dbr.ptr, Tk, nhk, hdk, 1e-6f, dq32.ptr, dk32.ptr, dv32.ptr, db32.ptr);
    hipLaunchKernelGGL(Glm5NextKdaShortConv4L2NormBetaPrefillBf16Kernel<false>, dim3(nhk, (Tk + 15) / 16), dim3(128), 0, nullptr,
                       dqkv.ptr, dcw.ptr, dcs.ptr, dbr.ptr, Tk, nhk, hdk, 1e-6f, dq16.ptr, dk16.ptr, dv16.ptr, db16.ptr);
    const float sc_kda = 1.0f / std::sqrt(float(hdk));
    hipLaunchKernelGGL(Glm5NextKdaPrefillWyWmmaBf16Kernel, dim3(nhk), dim3(256), 0, nullptr,
                       dq32.ptr, dk32.ptr, dv32.ptr, dld.ptr, db32.ptr, Tk, nhk, sc_kda, dlg.ptr, ds32.ptr,
                       dout32.ptr, dg_f.ptr, don.ptr, 1, 1e-5f);
    hipLaunchKernelGGL(Glm5NextKdaPrefillWyWmmaBf16LowPKernel, dim3(2 * nhk), dim3(128), 0, nullptr,
                       dq16.ptr, dk16.ptr, dv16.ptr, dld.ptr, db16.ptr, Tk, nhk, sc_kda, ds16.ptr, dy16_f16.ptr);
    hipLaunchKernelGGL(Glm5NextKdaGateNormF16Kernel<false>, dim3(nhk, (Tk + 3) / 4), dim3(128), 0, nullptr,
                       dy16_f16.ptr, dg_h.ptr, don.ptr, Tk, nhk, 1, 1e-5f, dout16.ptr);
    HIP_CHECK(hipDeviceSynchronize());
    CheckParity("P3A Split-V KdaPrefillWyWmmaBf16LowP + GateNormF16 vs FP32 WY", MaxAbsDiff(dout32.ToHost(), dout16.ToHost()), 1.5e-2f);
  }

  {
    // 3. Plan 3B: Glm5NextDsaScoreBlocksWmmaBf16BatchedKernel<8> vs BatchBf16 reference across qb=1,7,17,64!
    const int kpool = 4, NH = 32, D = 128;
    const int pos0 = 2045;
    for (int qb : {1, 7, 17, 64}) {
      const int max_nb = (pos0 + qb + kpool - 1) / kpool;
      const size_t stride = size_t(max_nb + 16);
      const auto hq = RandVec(rng, size_t(qb * NH * D), -0.5f, 0.5f);
      const auto hw = RandVec(rng, size_t(qb * NH), 0.1f, 1.5f);
      const auto hk_f = RandVec(rng, size_t(max_nb * D), -0.5f, 0.5f);
      std::vector<uint16_t> hk_b(hk_f.size());
      for (size_t i = 0; i < hk_f.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &hk_f[i], sizeof(u));
        hk_b[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
      }
      DevBuf<float> dq(hq), dw(hw), dref(size_t(qb) * stride), dbat(size_t(qb) * stride);
      DevBuf<uint16_t> dk(hk_b);
      HIP_CHECK(hipMemset(dref.ptr, 0, size_t(qb) * stride * sizeof(float)));
      HIP_CHECK(hipMemset(dbat.ptr, 0, size_t(qb) * stride * sizeof(float)));
      hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchBf16Kernel, dim3(max_nb), dim3(256), 0, nullptr,
                         dq.ptr, dw.ptr, dk.ptr, qb, pos0, kpool, max_nb, stride, NH, D, dref.ptr);
      hipLaunchKernelGGL(Glm5NextDsaScoreBlocksWmmaBf16BatchedKernel<8>, dim3((max_nb + 63) / 64, (qb + 7) / 8),
                         dim3(256), 0, nullptr, dq.ptr, dw.ptr, dk.ptr, qb, pos0, kpool, max_nb, stride, dbat.ptr);
      HIP_CHECK(hipDeviceSynchronize());
      const auto href = dref.ToHost();
      const auto hbat = dbat.ToHost();
      float max_d = 0.0f;
      for (int q = 0; q < qb; ++q) {
        const int nb_q = (pos0 + q + 1 + kpool - 1) / kpool;
        for (int b = 0; b < nb_q; ++b) {
          max_d = std::max(max_d, std::fabs(href[size_t(q) * stride + b] - hbat[size_t(q) * stride + b]));
        }
      }
      char lbl[80];
      std::snprintf(lbl, sizeof(lbl), "P3B DsaScoreBlocksWmmaBf16Batched<8> qb=%d vs BatchBf16", qb);
      CheckParity(lbl, max_d, 2.0e-2f);
    }

    // 4. Regression (High #2): ws.streams_f32_rows covers max_logit_rows for max_r in [17, 63] without overflow!
    const Glm5NextConfig cfg_ws{};
    {
      Glm5NextDeviceWorkspace ws32(cfg_ws, /*max_rows=*/32, /*max_ctx=*/128, /*max_kda_rank=*/64, /*max_logit_r=*/32);
      const float err32 = (ws32.streams_f32_rows >= 32 && ws32.streams_f32_full) ? 0.0f : 1.0f;
      CheckParity("P3A streams_f32_rows regression (max_r=32, max_logit_rows=32)", err32, 0.0f);
    }
    {
      Glm5NextDeviceWorkspace ws64(cfg_ws, /*max_rows=*/64, /*max_ctx=*/128, /*max_kda_rank=*/64, /*max_logit_r=*/32);
      const float err64 = (ws64.streams_f32_rows >= 32) ? 0.0f : 1.0f;
      CheckParity("P3A streams_f32_rows regression (max_r=64, max_logit_rows=32)", err64, 0.0f);
    }
  }
}

static void TestDedupK25(std::mt19937& rng) {
  auto to_f16 = [](const std::vector<float>& v) {
    std::vector<__half> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __float2half(v[i]);
    return out;
  };
  auto rand_tiles = [&](int I, int O, int K) {
    const size_t words = static_cast<size_t>(I / 16) * static_cast<size_t>(O / 16) *
                         static_cast<size_t>(crucible::TileDwords(K));
    std::vector<uint32_t> t(words);
    for (auto& w : t) w = rng();
    return t;
  };

  // Compare both route widths with single-row projections at identical K splits.
  {
    struct ShapeCase { int I; int O; int S; const char* tag; };
    for (const ShapeCase& sc : std::vector<ShapeCase>{{512, 256, 1, "stream_S1"},
                                                      {512, 256, 2, "stream_S2"},
                                                      {128, 128, 1, "xs_fallback"}}) {
      const int I = sc.I, O = sc.O, S = sc.S;
      const auto htg25 = rand_tiles(I, O, 25), htu25 = rand_tiles(I, O, 25);
      const auto htg35 = rand_tiles(I, O, 35), htu35 = rand_tiles(I, O, 35);
      DevBuf<uint32_t> dtg25(htg25), dtu25(htu25), dtg35(htg35), dtu35(htu35);
      Glm5NextDeviceExpert exps[2]{};
      exps[0].gate = {I, O, 25, dtg25.ptr, nullptr, nullptr, nullptr, nullptr};
      exps[0].up = {I, O, 25, dtu25.ptr, nullptr, nullptr, nullptr, nullptr};
      exps[1].gate = {I, O, 35, dtg35.ptr, nullptr, nullptr, nullptr, nullptr};
      exps[1].up = {I, O, 35, dtu35.ptr, nullptr, nullptr, nullptr, nullptr};
      DevBuf<Glm5NextDeviceExpert> d_exps(std::vector<Glm5NextDeviceExpert>{exps[0], exps[1]});

      const int T_b = 12;
      const std::vector<int> h_ids = {0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0};  // 8x K=25, 4x K=35
      const auto h_xh_g = to_f16(RandVec(rng, size_t(T_b * I), -0.4f, 0.4f));
      const auto h_xh_u = to_f16(RandVec(rng, size_t(T_b * I), -0.4f, 0.4f));
      DevBuf<int> d_ids(h_ids), d_nu(1);
      DevBuf<__half> d_xhg(h_xh_g), d_xhu(h_xh_u);
      DevBuf<float> d_pg_ref(size_t(T_b * S * O)), d_pu_ref(size_t(T_b * S * O));
      DevBuf<float> d_pg_s(size_t(T_b * S * O)), d_pu_s(size_t(T_b * S * O));
      DevBuf<float> d_pg_d4(size_t(T_b * S * O)), d_pu_d4(size_t(T_b * S * O));
      DevBuf<float> d_pg_d8(size_t(T_b * S * O)), d_pu_d8(size_t(T_b * S * O));
      DevBuf<Glm5NextMoeDedupBucket> d_bkts(kGlm5NextMoeDedupMaxBuckets);

      // Reference via Glm5NextExl3HalfGemvDirectKernel<1> (1 row per launch, exact K-split parity).
      const size_t lds_1 = size_t((I / 16) / S) * 8u * sizeof(uint32_t);
      for (int tk = 0; tk < T_b; ++tk) {
        const int e = h_ids[static_cast<size_t>(tk)];
        const int ek = (e == 0) ? 25 : 35;
        const uint32_t* tg_ptr = (e == 0) ? dtg25.ptr : dtg35.ptr;
        const uint32_t* tu_ptr = (e == 0) ? dtu25.ptr : dtu35.ptr;
        hipLaunchKernelGGL(Glm5NextExl3HalfGemvDirectKernel<1>, dim3(O / 128, S), dim3(256), lds_1, nullptr,
                           tg_ptr, d_xhg.ptr + size_t(tk) * I, d_pg_ref.ptr + size_t(tk * S) * O, I, O, ek, S);
        hipLaunchKernelGGL(Glm5NextExl3HalfGemvDirectKernel<1>, dim3(O / 128, S), dim3(256), lds_1, nullptr,
                           tu_ptr, d_xhu.ptr + size_t(tk) * I, d_pu_ref.ptr + size_t(tk * S) * O, I, O, ek, S);
      }
      // Use a different split to check the scale of the reference outputs.
      if (I == 512 && S == 1) {
        const int s_chk = 4;
        const size_t lds_chk = size_t((I / 16) / s_chk) * 8u * sizeof(uint32_t);
        DevBuf<float> d_chk25(size_t(s_chk * O)), d_chk35(size_t(s_chk * O));
        hipLaunchKernelGGL(Glm5NextExl3HalfGemvDirectKernel<1>, dim3(O / 128, s_chk), dim3(256), lds_chk, nullptr,
                           dtg25.ptr, d_xhg.ptr, d_chk25.ptr, I, O, 25, s_chk);
        hipLaunchKernelGGL(Glm5NextExl3HalfGemvDirectKernel<1>, dim3(O / 128, s_chk), dim3(256), lds_chk, nullptr,
                           dtg35.ptr, d_xhg.ptr + size_t(I), d_chk35.ptr, I, O, 35, s_chk);
        HIP_CHECK(hipDeviceSynchronize());
        const auto h_c25 = d_chk25.ToHost(), h_c35 = d_chk35.ToHost();
        const auto h_ref_g = d_pg_ref.ToHost();
        std::vector<float> sum25(O, 0.0f), sum35(O, 0.0f);
        for (int s_i = 0; s_i < s_chk; ++s_i) {
          for (int o = 0; o < O; ++o) {
            sum25[o] += h_c25[size_t(s_i) * O + o];
            sum35[o] += h_c35[size_t(s_i) * O + o];
          }
        }
        std::vector<float> r25(h_ref_g.begin(), h_ref_g.begin() + O);
        std::vector<float> r35(h_ref_g.begin() + O, h_ref_g.begin() + 2 * O);
        CheckParity("v0447 K=25/35 vs scalar S=4",
                    std::max(MaxAbsDiff(sum25, r25), MaxAbsDiff(sum35, r35)), 1.0e-5f);
      }
      const size_t lds_d = ((((I / 16) / S) & 15) == 0) ? 0u : (4u * lds_1);
      hipLaunchKernelGGL(Glm5NextMoeExl3HalfGemvKernel, dim3(O / 128, T_b * S, 2), dim3(256), lds_1, nullptr,
                         d_exps.ptr, d_ids.ptr, d_xhg.ptr, d_xhu.ptr, d_pg_s.ptr, d_pu_s.ptr, I, O, 0, S);
      hipLaunchKernelGGL(Glm5NextMoeDedupSmallBatchKernel, dim3(1), dim3(256), 0, nullptr,
                         d_ids.ptr, T_b, d_bkts.ptr, d_nu.ptr);
      hipLaunchKernelGGL(Glm5NextMoeDedupHalfGemvKernel<4>, dim3(O / 128, T_b * S, 2), dim3(256), lds_d, nullptr,
                         d_exps.ptr, d_bkts.ptr, d_nu.ptr, d_xhg.ptr, d_xhu.ptr, d_pg_d4.ptr, d_pu_d4.ptr, I, O, 0, S);
      hipLaunchKernelGGL(Glm5NextMoeDedupHalfGemvKernel<8>, dim3(O / 128, T_b * S, 2), dim3(256), lds_d, nullptr,
                         d_exps.ptr, d_bkts.ptr, d_nu.ptr, d_xhg.ptr, d_xhu.ptr, d_pg_d8.ptr, d_pu_d8.ptr, I, O, 0, S);
      HIP_CHECK(hipDeviceSynchronize());
      const auto ref_g = d_pg_ref.ToHost(), ref_u = d_pu_ref.ToHost();
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "v0447 MoeExl3 K25+K35 (%s) == Direct", sc.tag);
      CheckParity(lbl, std::max(MaxAbsDiff(ref_g, d_pg_s.ToHost()), MaxAbsDiff(ref_u, d_pu_s.ToHost())), 0.0f);
      std::snprintf(lbl, sizeof(lbl), "v0447 MoeDedup<4> K25+K35 (%s) == Direct", sc.tag);
      CheckParity(lbl, std::max(MaxAbsDiff(ref_g, d_pg_d4.ToHost()), MaxAbsDiff(ref_u, d_pu_d4.ToHost())), 0.0f);
      std::snprintf(lbl, sizeof(lbl), "v0447 MoeDedup<8> K25+K35 (%s) == Direct", sc.tag);
      CheckParity(lbl, std::max(MaxAbsDiff(ref_g, d_pg_d8.ToHost()), MaxAbsDiff(ref_u, d_pu_d8.ToHost())), 0.0f);

      // The specialized launch must cover every K=25 row and leave other widths untouched.
      for (int row = 0; row < T_b; ++row) {
        if (h_ids[row] != 0) continue;
        const size_t offset = size_t(row) * S * O;
        HIP_CHECK(hipMemset(d_pg_d4.ptr + offset, 0xff, size_t(S) * O * sizeof(float)));
        HIP_CHECK(hipMemset(d_pg_d8.ptr + offset, 0xff, size_t(S) * O * sizeof(float)));
      }
      hipLaunchKernelGGL((Glm5NextMoeDedupHalfGemvKernel<4, true>), dim3(O / 128, T_b * S, 2), dim3(256), lds_d,
                         nullptr, d_exps.ptr, d_bkts.ptr, d_nu.ptr, d_xhg.ptr, d_xhu.ptr, d_pg_d4.ptr, d_pu_d4.ptr, I, O, 0, S);
      hipLaunchKernelGGL((Glm5NextMoeDedupHalfGemvKernel<8, true>), dim3(O / 128, T_b * S, 2), dim3(256), lds_d,
                         nullptr, d_exps.ptr, d_bkts.ptr, d_nu.ptr, d_xhg.ptr, d_xhu.ptr, d_pg_d8.ptr, d_pu_d8.ptr, I, O, 0, S);
      HIP_CHECK(hipDeviceSynchronize());
      for (const auto* buf : {&d_pg_d4, &d_pg_d8}) {
        const auto result = buf->ToHost();
        CheckParity("K25 staged activations (bits)",
                    std::memcmp(ref_g.data(), result.data(), ref_g.size() * sizeof(float)) == 0 ? 0.0f : 1.0f, 0.0f);
      }
    }
  }

}

// A sequence of 64-row reference blocks keeps the same K order and uses an independent load schedule.
static void TestGroupedMoePipeline(std::mt19937& rng) {
  constexpr int I = 384, O = 256;
  const std::vector<int> counts{65, 79, 80, 81, 95, 96, 97, 111, 112, 113, 127, 128,
                                129, 143, 160, 176, 192, 193, 255, 256, 321, 511};
  for (int k : {25, 35}) {
    std::vector<uint32_t> tiles(size_t(I / 16) * (O / 16) * crucible::TileDwords(k));
    for (auto& word : tiles) word = rng();
    std::fill_n(tiles.begin(), crucible::TileDwords(k), 0u);
    std::fill_n(tiles.end() - crucible::TileDwords(k), crucible::TileDwords(k), ~0u);
    DevBuf<uint32_t> w(tiles);
    DevBuf<__half> scales(std::vector<__half>(O, __float2half(-0.25f)));
    Glm5NextDeviceExpert expert{};
    expert.gate = {I, O, k, w.ptr, nullptr, scales.ptr, nullptr, nullptr};
    DevBuf<Glm5NextDeviceExpert> experts(std::vector<Glm5NextDeviceExpert>{expert});
    std::vector<Glm5NextMoeWmmaTask> high, ref;
    int rows = 0;
    for (int count : counts) {
      for (int m = 0; m < count; m += 64) {
        for (int b = 0; b < O / 16; b += 8) {
          ref.push_back({0, rows, count, m, b});
          if (m % kGlm5NextMoeTaskRowSpan == 0) high.push_back(ref.back());
        }
      }
      rows += count;
    }
    std::vector<__half> x(size_t(rows) * I);
    for (auto& v : x) v = __float2half(float(int(rng() % 2049) - 1024) / 1024.0f);
    DevBuf<__half> packed(x), expected(size_t(rows) * O), actual(size_t(rows) * O);
    DevBuf<Glm5NextMoeWmmaTask> old_tasks(ref), new_tasks(high);
    DevBuf<int> sizes(std::vector<int>{int(ref.size()), int(high.size())});
    HIP_CHECK(hipMemset(actual.ptr, 0xff, size_t(rows) * O * sizeof(__half)));
    hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf4W64Kernel, dim3(ref.size()), dim3(128), 0, nullptr,
                       experts.ptr, old_tasks.ptr, sizes.ptr, packed.ptr, expected.ptr, I, O, 0);
    hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf8W128Kernel, dim3(high.size() + 1), dim3(256), 0, nullptr,
                       experts.ptr, new_tasks.ptr, sizes.ptr + 1, packed.ptr, actual.ptr, I, O, 0);
    HIP_CHECK(hipDeviceSynchronize());
    const auto a = expected.ToHost(), b = actual.ToHost();
    CheckParity("MoE packed WMMA pipeline vs 64-row blocks (bits)",
                std::memcmp(a.data(), b.data(), a.size() * sizeof(__half)) == 0 ? 0.0f : 1.0f, 0.0f);
  }
}

// The last pool can be partial. Ties at the cutoff must keep the lowest pool IDs.
static void TestDsaPoolOrder() {
  constexpr int rows = 17, topk = 2048, kpool = 4;
  constexpr int sel_stride = DsaSelectionStride(topk, kpool);
  std::mt19937 rng(2911);
  std::vector<int> starts{2039, 2048, 12287};
  for (int keys : glm5next_test::kLongDsaLengths) starts.push_back(keys - rows);
  for (int pos : starts) {
    const int stride = (pos + rows + 3) / 4;
    std::vector<float> scores(size_t(rows) * stride);
    for (int q = 0; q < rows; ++q) {
      for (int b = 0; b < stride; ++b) {
        scores[size_t(q) * stride + b] = glm5next_test::DsaTestScore(rng, q);
      }
    }
    DevBuf<float> input(scores);
    DevBuf<int> ref(rows * sel_stride), got(rows * sel_stride), ref_count(rows), got_count(rows);
    hipLaunchKernelGGL(Glm5NextDsaTopKSelectBatchKernel, dim3(rows), dim3(256), 0, nullptr,
                       input.ptr, size_t(stride), rows, pos, kpool, topk, 1, sel_stride, ref.ptr, ref_count.ptr);
    LaunchGlm5NextDsaPrefillSelect(input.ptr, stride, rows, pos, kpool, topk, true, sel_stride,
                                  got.ptr, got_count.ptr, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto count = ref_count.ToHost();
    const auto got_cnt = got_count.ToHost();
    const auto expected = ref.ToHost(), actual = got.ToHost();
    bool same = count == got_cnt;
    for (int q = 0; q < rows; ++q) {
      const auto oracle = glm5next_test::DsaOracle(scores.data() + size_t(q) * stride, pos + q + 1, kpool, topk, true);
      same &= (count[q] == static_cast<int>(oracle.size()));
      const auto start = expected.begin() + q * sel_stride;
      same &= std::equal(oracle.begin(), oracle.end(), start);
      same &= std::equal(start, start + count[q], actual.begin() + q * sel_stride);
    }
    CheckParity("DSA pool order and partial tails", same ? 0.0f : 1.0f, 0.0f);
  }
}

static void TestV0447PrefillTurboParity(std::mt19937& rng) {
  TestDsaPoolOrder();
  std::printf("--- v0.44.7 Prefill MALL-Strip K=6 + 4K MoE + Split-V KDA WY + MLA BQ=2 / DSA Scatter Parity ---\n");

  // 1. MoE 4K unblock: split short tasks and pipelined 8-wave tasks
  //    + cnt=270 (256+14 split into hi + lo) + 8-row LDS-transposed GroupedMidKernel vs exact single-row GEMV!
  {
    const int H_m = 256, I_m = 128, E_m = 6;
    const int A_h = H_m / 16, B_i = I_m / 16, A_i = I_m / 16, B_h = H_m / 16;
    const int T25 = crucible::TileDwords(25), T35 = crucible::TileDwords(35);
    std::vector<uint32_t> t_gu25(size_t(B_i) * A_h * T25), t_gu35(size_t(B_i) * A_h * T35);
    std::vector<uint32_t> t_dn25(size_t(B_h) * A_i * T25), t_dn35(size_t(B_h) * A_i * T35);
    for (auto& w : t_gu25) w = static_cast<uint32_t>(rng());
    for (auto& w : t_gu35) w = static_cast<uint32_t>(rng());
    for (auto& w : t_dn25) w = static_cast<uint32_t>(rng());
    for (auto& w : t_dn35) w = static_cast<uint32_t>(rng());
    std::vector<__half> sh_h(H_m), sh_i(I_m);
    for (int i = 0; i < H_m; ++i) sh_h[i] = __float2half(0.11f + 0.04f * float(i & 7) / 7.0f);
    for (int i = 0; i < I_m; ++i) sh_i[i] = __float2half(0.12f + 0.04f * float(i & 7) / 7.0f);
    DevBuf<uint32_t> d_gu25(t_gu25), d_gu35(t_gu35), d_dn25(t_dn25), d_dn35(t_dn35);
    DevBuf<__half> d_sh_h(sh_h), d_sh_i(sh_i);

    std::vector<Glm5NextDeviceExpert> h_exps(E_m);
    for (int e = 0; e < E_m; ++e) {
      const bool is35 = (e & 1) != 0;
      const int lk = is35 ? 35 : 25;
      h_exps[e].gate = Glm5NextLinearRef{H_m, I_m, lk, is35 ? d_gu35.ptr : d_gu25.ptr, d_sh_h.ptr, d_sh_i.ptr, nullptr, nullptr};
      h_exps[e].up = h_exps[e].gate;
      h_exps[e].down = Glm5NextLinearRef{I_m, H_m, lk, is35 ? d_dn35.ptr : d_dn25.ptr, d_sh_i.ptr, d_sh_h.ptr, nullptr, nullptr};
    }
    DevBuf<Glm5NextDeviceExpert> d_exps(h_exps);

    // Counts: e0(K25)=11 (lo live=1), e1(K35)=64 (lo live=4), e2(K25)=71 (hi single-pass live=5),
    // e3(K35)=128 (hi single-pass live=8), e4(K25)=185 (hi 2-pass 128+57), e5(K35)=277 (hi 2-pass 256 + lo 21)!
    // Total = 11+64+71+128+185+277 = 736 = 92 tokens x K=8!
    const int target_cnts[6] = {11, 64, 71, 128, 185, 277};
    const int T_4k = 92, K_4k = 8, tk_4k = T_4k * K_4k;
    std::vector<int> h_ids;
    h_ids.reserve(tk_4k);
    for (int e = 0; e < E_m; ++e) {
      for (int c = 0; c < target_cnts[e]; ++c) h_ids.push_back(e);
    }
    const auto h_wt = RandVec(rng, size_t(tk_4k), 0.1f, 0.5f);
    const auto h_x = RandVec(rng, size_t(T_4k * H_m), -0.35f, 0.35f);
    DevBuf<int> d_ids(h_ids), d_tok_row(tk_4k), d_exp_row(tk_4k), d_row_tk(tk_4k);
    DevBuf<int> d_tcnts(6 + 2 * kMoeMaxExperts);
    const int cap_b = 256;
    DevBuf<Glm5NextMoeWmmaTask> d_tasks(6 * cap_b);
    DevBuf<float> d_wt(h_wt), d_x(h_x), d_out_grp(size_t(T_4k * H_m)), d_out_ref(size_t(T_4k * H_m));
    DevBuf<__half> d_xh_g(size_t(tk_4k * H_m)), d_xh_u(size_t(tk_4k * H_m)), d_xh_d(size_t(tk_4k * I_m));
    DevBuf<__half> d_pg_h(size_t(tk_4k * I_m)), d_pu_h(size_t(tk_4k * I_m)), d_pd_h(size_t(tk_4k * H_m));
    DevBuf<float> d_pg_f(size_t(tk_4k * I_m)), d_pu_f(size_t(tk_4k * I_m)), d_pd_f(size_t(tk_4k * H_m));

    hipLaunchKernelGGL(Glm5NextMoeBuildGroupedTasksKernel, dim3(1), dim3(256), 0, nullptr, d_ids.ptr, d_exps.ptr,
                       T_4k, K_4k, E_m, H_m, I_m, cap_b, d_tok_row.ptr, d_exp_row.ptr, d_row_tk.ptr, d_tasks.ptr,
                       d_tcnts.ptr);
    const int* d_es = d_tcnts.ptr + 6;
    const int* d_ec = d_tcnts.ptr + 6 + kMoeMaxExperts;
    hipLaunchKernelGGL(Glm5NextMoeGroupedInKernel, dim3(H_m / 128, (tk_4k + 7) / 8), dim3(256), 0, nullptr,
                       d_x.ptr, d_exps.ptr, d_tok_row.ptr, d_exp_row.ptr, d_es, d_ec, tk_4k, H_m, d_xh_g.ptr, d_xh_u.ptr);
    {
      DevBuf<__half> stripe(T_4k * H_m), gate(tk_4k * H_m), up(tk_4k * H_m);
      hipLaunchKernelGGL(Glm5NextMoeStageInputKernel, dim3(H_m / 128, (T_4k + 7) / 8), dim3(256), 0, nullptr,
                         d_x.ptr, stripe.ptr, T_4k, H_m);
      hipLaunchKernelGGL(Glm5NextMoeGroupedTileInKernel, dim3((tk_4k + 7) / 8, H_m / 128), dim3(256), 0, nullptr,
                         stripe.ptr, d_exps.ptr, d_tok_row.ptr, d_exp_row.ptr, d_es, d_ec, tk_4k, H_m,
                         gate.ptr, up.ptr, T_4k);
      CheckPrefillBits("MoE stripe gate", d_xh_g, gate);
      CheckPrefillBits("MoE stripe up", d_xh_u, up);
    }
    const int max_m = Glm5NextMoeTileBounds(E_m, tk_4k).all;
    hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf4W64Kernel, dim3(max_m * (I_m / 128)), dim3(128), 0, nullptr,
                       d_exps.ptr, d_tasks.ptr, d_tcnts.ptr, d_xh_g.ptr, d_pg_h.ptr, H_m, I_m, 0);
    hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf8W128Kernel, dim3(max_m * (I_m / 128)), dim3(256), 0, nullptr,
                       d_exps.ptr, d_tasks.ptr + cap_b, d_tcnts.ptr + 1, d_xh_g.ptr, d_pg_h.ptr, H_m, I_m, 0);
    hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf4W64Kernel, dim3(max_m * (I_m / 128)), dim3(128), 0, nullptr,
                       d_exps.ptr, d_tasks.ptr, d_tcnts.ptr, d_xh_u.ptr, d_pu_h.ptr, H_m, I_m, 1);
    hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf8W128Kernel, dim3(max_m * (I_m / 128)), dim3(256), 0, nullptr,
                       d_exps.ptr, d_tasks.ptr + cap_b, d_tcnts.ptr + 1, d_xh_u.ptr, d_pu_h.ptr, H_m, I_m, 1);
    hipLaunchKernelGGL(Glm5NextMoeGroupedMidKernel, dim3(I_m / 128, (tk_4k + 7) / 8), dim3(256), 0, nullptr,
                       d_exps.ptr, d_exp_row.ptr, d_es, d_ec, d_pg_h.ptr, d_pu_h.ptr, tk_4k, I_m, 10.0f, d_xh_d.ptr);
    hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf4W64Kernel, dim3(max_m * (H_m / 128)), dim3(128), 0, nullptr,
                       d_exps.ptr, d_tasks.ptr + 3 * cap_b, d_tcnts.ptr + 3, d_xh_d.ptr, d_pd_h.ptr, I_m, H_m, 2);
    hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf8W128Kernel, dim3(max_m * (H_m / 128)), dim3(256), 0, nullptr,
                       d_exps.ptr, d_tasks.ptr + 4 * cap_b, d_tcnts.ptr + 4, d_xh_d.ptr, d_pd_h.ptr, I_m, H_m, 2);
    hipLaunchKernelGGL(Glm5NextMoeGroupedCombineKernel, dim3((T_4k * (H_m / 128) + 7) / 8), dim3(256), 0, nullptr,
                       d_exps.ptr, d_ids.ptr, d_wt.ptr, d_row_tk.ptr, d_pd_h.ptr, nullptr, T_4k, K_4k, H_m, d_out_grp.ptr);

    // Exact single-row GEMV reference.
    hipLaunchKernelGGL(Glm5NextMoeExl3InKernel, dim3((tk_4k * (H_m / 128) + 7) / 8), dim3(256), 0, nullptr,
                       d_x.ptr, d_exps.ptr, d_ids.ptr, T_4k, K_4k, H_m, d_xh_g.ptr, d_xh_u.ptr);
    hipLaunchKernelGGL(Glm5NextMoeExl3HalfGemvKernel, dim3(I_m / 128, tk_4k, 2), dim3(256),
                       size_t(A_h * 8) * sizeof(uint32_t), nullptr, d_exps.ptr, d_ids.ptr, d_xh_g.ptr, d_xh_u.ptr,
                       d_pg_f.ptr, d_pu_f.ptr, H_m, I_m, 0, 1);
    hipLaunchKernelGGL(Glm5NextMoeOutSwiGluDownInKernel, dim3((tk_4k * (I_m / 128) + 7) / 8), dim3(256), 0, nullptr,
                       d_exps.ptr, d_ids.ptr, d_pg_f.ptr, d_pu_f.ptr, T_4k, K_4k, I_m, 10.0f, d_xh_d.ptr, 1);
    hipLaunchKernelGGL(Glm5NextMoeExl3HalfGemvKernel, dim3(H_m / 128, tk_4k, 1), dim3(256),
                       size_t(A_i * 8) * sizeof(uint32_t), nullptr, d_exps.ptr, d_ids.ptr, d_xh_d.ptr, d_xh_d.ptr,
                       d_pd_f.ptr, d_pd_f.ptr, I_m, H_m, 1, 1);
    hipLaunchKernelGGL(Glm5NextMoeDownOutCombineKernel, dim3((T_4k * (H_m / 128) + 7) / 8), dim3(256), 0, nullptr,
                       d_exps.ptr, d_ids.ptr, d_wt.ptr, d_pd_f.ptr, nullptr, T_4k, K_4k, H_m, d_out_ref.ptr, 1);
    HIP_CHECK(hipDeviceSynchronize());
    CheckParity("v0.44.7 MoE 256-row split Half4W64/Half8W128 (cnt=185,277) + 8-row LDS GroupedMid vs R=1",
                MaxAbsDiff(d_out_ref.ToHost(), d_out_grp.ToHost()), 1.5e-2f);
  }

  // 2. MALL-resident 16 MiB strip K=6 HalfGemmOut (multi-strip!) + FP16 output + FP16 input + exact fail-closed guard!
  {
    const int I_s = 512, O_s = 512, M_s = 544;  // M >= 512 triggers MALL-strip HalfGemmOut!
    const int A_s = I_s / 16, B_s = O_s / 16;
    std::vector<uint32_t> h_tiles(size_t(B_s) * A_s * 48u);
    for (auto& w : h_tiles) w = static_cast<uint32_t>(rng());
    std::vector<__half> h_suh(I_s), h_svh(O_s);
    for (int i = 0; i < I_s; ++i) h_suh[i] = __float2half(0.11f + 0.04f * float(i & 7) / 7.0f);
    for (int i = 0; i < O_s; ++i) h_svh[i] = __float2half(0.12f + 0.04f * float(i & 7) / 7.0f);
    const auto h_x32 = RandVec(rng, size_t(M_s * I_s), -0.35f, 0.35f);
    std::vector<__half> h_x16(h_x32.size());
    for (size_t i = 0; i < h_x32.size(); ++i) h_x16[i] = __float2half_rn(h_x32[i]);

    DevBuf<uint32_t> d_tiles(h_tiles);
    DevBuf<__half> d_suh(h_suh), d_svh(h_svh), d_x16(h_x16);
    DevBuf<float> d_x32(h_x32), d_y_ref(size_t(M_s * O_s)), d_y_strip32(size_t(M_s * O_s)), d_y_f16in(size_t(M_s * O_s));
    DevBuf<__half> d_y_strip16(size_t(M_s * O_s));
    DevBuf<__half> d_xh(size_t(M_s * I_s)), d_xhp(size_t(M_s * I_s));
    // Force half_copy_elems = 512 * 256 so O=512 splits into TWO 256-col strips!
    DevBuf<__half> d_hcopy(size_t(I_s) * 256u);
    DevBuf<uint8_t> d_hdesc(2048u + size_t(128) * sizeof(crucible::Exl3GemmItem));
    DevBuf<float> d_part(size_t(4 * O_s));
    DevBuf<unsigned> d_done(size_t(O_s / 128));
    HIP_CHECK(hipMemset(d_done.ptr, 0, size_t(O_s / 128) * sizeof(unsigned)));

    Glm5NextLinearRef lin{I_s, O_s, 6, d_tiles.ptr, d_suh.ptr, d_svh.ptr, nullptr, nullptr};
    Glm5NextExl3Scratch sc{};
    sc.max_io = size_t(O_s);
    sc.max_in_io = size_t(I_s);
    sc.partial_elems = size_t(4 * O_s);
    sc.exl3_r = M_s;
    sc.xh = d_xh.ptr;
    sc.xh_packed = d_xhp.ptr;
    sc.xh_packed_elems = size_t(M_s * I_s);
    sc.half_copy = d_hcopy.ptr;
    sc.half_copy_elems = size_t(I_s) * 256u;
    sc.half_desc = d_hdesc.ptr;
    sc.half_desc_max_items = 128;
    sc.partial = d_part.ptr;
    sc.done = d_done.ptr;

    // Reference: PrefillK6Out128W4Kernel (no HalfGemmOut copy).
    hipLaunchKernelGGL(Glm5NextExl3InPackedKernel, dim3((M_s * (I_s / 128) + 7) / 8), dim3(256), 0, nullptr,
                       d_x32.ptr, d_suh.ptr, d_xhp.ptr, M_s, I_s);
    {
      DevBuf<__half> got(M_s * I_s);
      hipLaunchKernelGGL(Glm5NextFloatPackKernel, dim3(I_s / 128, (M_s + 7) / 8), dim3(256), 0, nullptr,
                         d_x32.ptr, d_suh.ptr, got.ptr, M_s, I_s);
      CheckPrefillBits("Packed FP32 input transpose", d_xhp, got);
    }
    hipLaunchKernelGGL(Glm5NextExl3PrefillK6Out128W4Kernel<false>, dim3((M_s + 127) / 128, O_s / 128), dim3(128), 0, nullptr,
                       d_tiles.ptr, d_xhp.ptr, d_svh.ptr, nullptr, d_y_ref.ptr, I_s, O_s, O_s, M_s);
    // 2-strip MALL HalfGemmOutKernel<1> (FP32 out), HalfGemmOutF16Kernel<1> (FP16 out), and FP16 in.
    LaunchGlm5NextLinearEx(lin, d_x32.ptr, M_s, O_s, d_y_strip32.ptr, sc, nullptr, false, false, false);
    LaunchGlm5NextLinearEx(lin, d_x32.ptr, M_s, O_s, d_y_strip16.ptr, sc, nullptr, false, false, true);
    LaunchGlm5NextLinearEx(lin, d_x16.ptr, M_s, O_s, d_y_f16in.ptr, sc, nullptr, false, true, false);
    // A one-row tail must rebase the gate with the same offset as the input.
    constexpr int n = 513;
    DevBuf<__half> g16(h_x16), gated(n * I_s);
    DevBuf<float> norm(RandVec(rng, I_s, 0.7f, 1.3f)), a(n * O_s), b(n * O_s);
    for (int cap : {513, 512}) {
      auto scratch = sc;
      scratch.exl3_r = cap;
      scratch.xh_packed_elems = size_t(cap) * I_s;
      const Glm5NextGatePack gate{g16.ptr, cap == n ? norm.ptr : nullptr, 1e-5f, false};
      hipLaunchKernelGGL(Glm5NextKdaGateNormF16Kernel<true>, dim3(I_s/128, (n+3)/4), dim3(128), 0, nullptr,
                         d_x16.ptr, gate.gate, gate.norm, n, I_s/128, 0, gate.eps, gated.ptr);
      HIP_CHECK(hipGetLastError());
      LaunchGlm5NextLinearEx(lin, gated.ptr, n, O_s, a.ptr, scratch, nullptr, false, true, false);
      LaunchGlm5NextLinearEx(lin, d_x16.ptr, n, O_s, b.ptr, scratch, nullptr, false, true, false, gate);
      CheckPrefillBits("KDA gate pack through K=6", a, b);
    }
    // Small FP16 tail (M=5 < 16) must execute cleanly on K6OutKernel<true> without falling through to FP32.
    DevBuf<__half> d_y_tail16(size_t(5 * O_s));
    LaunchGlm5NextLinearEx(lin, d_x32.ptr, 5, O_s, d_y_tail16.ptr, sc, nullptr, false, false, true);
    HIP_CHECK(hipDeviceSynchronize());

    const auto hy_ref = d_y_ref.ToHost();
    const auto hy_s32 = d_y_strip32.ToHost();
    const auto hy_s16 = d_y_strip16.ToHost();
    const auto hy_f16in = d_y_f16in.ToHost();
    const auto hy_tail16 = d_y_tail16.ToHost();
    CheckParity("v0.44.7 K=6 2-strip MALL HalfGemmOut FP32 vs PrefillK6Out128W4", MaxAbsDiff(hy_ref, hy_s32), 2.0e-3f);
    float max_f16_out = 0.0f, max_tail16 = 0.0f;
    for (size_t i = 0; i < hy_ref.size(); ++i) {
      max_f16_out = std::max(max_f16_out, std::fabs(hy_ref[i] - __half2float(hy_s16[i])));
    }
    for (size_t i = 0; i < size_t(5 * O_s); ++i) {
      max_tail16 = std::max(max_tail16, std::fabs(hy_ref[i] - __half2float(hy_tail16[i])));
    }
    CheckParity("v0.44.7 K=6 2-strip MALL HalfGemmOutF16 vs FP32 ref", max_f16_out, 1.5e-2f);
    CheckParity("v0.44.7 K=6 Exl3InPackedF16 vs FP32 input", MaxAbsDiff(hy_ref, hy_f16in), 1.5e-2f);
    CheckParity("v0.44.7 K=6 FP16-out small tail (M=5) vs FP32 ref", max_tail16, 1.5e-2f);

    // Fail-closed: CRUCIBLE_EXACT / exact_decode=true must reject FP16 I/O!
    bool exact_threw = false;
    try {
      LaunchGlm5NextLinearEx(lin, d_x32.ptr, M_s, O_s, d_y_strip16.ptr, sc, nullptr, /*exact_decode=*/true, false, true);
    } catch (const std::invalid_argument&) {
      exact_threw = true;
    }
    CheckParity("v0.44.7 LaunchGlm5NextLinearEx exact_decode rejects dst_is_f16", exact_threw ? 0.0f : 1.0f, 0.0f);
  }

  // 3. Split-V KDA WY (<24 KiB LDS, zero ws.kda_f!) + FP16 ws.kda_qkv + FP16 ws.kda_attn_out + nt=16 ShortConv4
  //    across non-multiple-of-16/32 lengths T = {17, 48, 70} (verifying output, recurrent S, AND conv state!).
  for (int Tk : {17, 48, 70}) {
    const int nhk = 4, hdk = 128, kwk = nhk * hdk, ch = 3 * kwk;
    const auto hqkv = RandVec(rng, size_t(Tk * ch), -0.5f, 0.5f);
    std::vector<__half> hqkv_h(hqkv.size());
    for (size_t i = 0; i < hqkv.size(); ++i) hqkv_h[i] = __float2half_rn(hqkv[i]);
    const auto hcw = RandVec(rng, size_t(ch * 4), -0.4f, 0.4f);
    const auto hcs = RandVec(rng, size_t(3 * ch), -0.3f, 0.3f);
    const auto hbr = RandVec(rng, size_t(Tk * nhk), -1.0f, 1.0f);
    auto hld = RandVec(rng, size_t(Tk * kwk), -2.0f, -0.05f);
    // Separate multiply and add would round this pair to a different Q9.7 decay.
    if (Tk == 70) {
      hld[0] = -0.003f;
      hld[kwk] = -0.14050312340259552f;
    }
    const auto hg_f = RandVec(rng, size_t(Tk * kwk), -3.0f, 3.0f);
    const auto hon = RandVec(rng, size_t(hdk), 0.7f, 1.3f);
    std::vector<__half> hg_h(hg_f.size());
    for (size_t i = 0; i < hg_f.size(); ++i) hg_h[i] = __float2half_rn(crucible::ClampFp16Range(hg_f[i]));

    DevBuf<float> dqkv32(hqkv), dcw(hcw), dcs32(hcs), dcs16(hcs), dbr(hbr), dld(hld), dg_f(hg_f), don(hon);
    DevBuf<__half> dqkv16(hqkv_h), dg_h(hg_h), dy_f16(Tk * kwk), dout_f16(Tk * kwk);
    DevBuf<float> dq32(Tk * kwk), dk32(Tk * kwk), dv32(Tk * kwk), db32(Tk * nhk), db16(Tk * nhk);
    DevBuf<uint16_t> dq16(Tk * kwk), dk16(Tk * kwk), dv16(Tk * kwk);
    DevBuf<float> dlg(Tk * kwk), dout32(Tk * kwk), dout16_f32(Tk * kwk);
    std::vector<uint16_t> hs0(size_t(nhk * hdk * hdk), 0u);
    DevBuf<uint16_t> ds32(hs0), ds16(hs0);

    // Exact FP32 reference WY pipeline.
    hipLaunchKernelGGL(Glm5NextKdaShortConv4L2NormBetaPrefillKernel, dim3(nhk, (Tk + 15) / 16), dim3(128), 0, nullptr,
                       dqkv32.ptr, dcw.ptr, dcs32.ptr, dbr.ptr, Tk, nhk, hdk, 1e-6f, dq32.ptr, dk32.ptr, dv32.ptr, db32.ptr);
    hipLaunchKernelGGL(Glm5NextKdaShortConv4SaveStateKernel<false>, dim3((ch + 255) / 256), dim3(256), 0, nullptr,
                       dqkv32.ptr, Tk, ch, dcs32.ptr);
    const float sc_kda = 1.0f / std::sqrt(float(hdk));
    hipLaunchKernelGGL(Glm5NextKdaPrefillWyWmmaBf16Kernel, dim3(nhk), dim3(256), 0, nullptr,
                       dq32.ptr, dk32.ptr, dv32.ptr, dld.ptr, db32.ptr, Tk, nhk, sc_kda, dlg.ptr, ds32.ptr,
                       dout32.ptr, dg_f.ptr, don.ptr, 1, 1e-5f);

    // Split-V FP16-qkv + FP16-attn_out low-precision pipeline.
    hipLaunchKernelGGL(Glm5NextKdaShortConv4L2NormBetaPrefillBf16Kernel<true>, dim3(nhk, (Tk + 15) / 16), dim3(128), 0,
                       nullptr, dqkv16.ptr, dcw.ptr, dcs16.ptr, dbr.ptr, Tk, nhk, hdk, 1e-6f, dq16.ptr, dk16.ptr,
                       dv16.ptr, db16.ptr);
    hipLaunchKernelGGL(Glm5NextKdaShortConv4SaveStateKernel<true>, dim3((ch + 255) / 256), dim3(256), 0, nullptr,
                       dqkv16.ptr, Tk, ch, dcs16.ptr);
    hipLaunchKernelGGL(Glm5NextKdaPrefillWyWmmaBf16LowPKernel, dim3(2 * nhk), dim3(128), 0, nullptr,
                       dq16.ptr, dk16.ptr, dv16.ptr, dld.ptr, db16.ptr, Tk, nhk, sc_kda, ds16.ptr, dy_f16.ptr);
    hipLaunchKernelGGL(Glm5NextKdaGateNormF16Kernel<false>, dim3(nhk, (Tk + 3) / 4), dim3(128), 0, nullptr,
                       dy_f16.ptr, dg_h.ptr, don.ptr, Tk, nhk, 1, 1e-5f, dout16_f32.ptr);
    hipLaunchKernelGGL(Glm5NextKdaGateNormF16Kernel<true>, dim3(nhk, (Tk + 3) / 4), dim3(128), 0, nullptr,
                       dy_f16.ptr, dg_h.ptr, don.ptr, Tk, nhk, 1, 1e-5f, dout_f16.ptr);
    HIP_CHECK(hipDeviceSynchronize());

    // Compare every tail length with the original low-precision recurrence and a nonzero BF16 state.
    if (Tk == 70) {
      auto seed = hs0;
      for (size_t i = 0; i < seed.size(); ++i) seed[i] = uint16_t(0x3c00u + (i % 255) + ((i & 1) << 15));
      for (int rows = 1; rows <= Tk; ++rows) {
        DevBuf<uint16_t> old_state(seed), new_state(seed);
        DevBuf<__half> old_y(rows * kwk), new_y(rows * kwk);
        hipLaunchKernelGGL(Glm5NextKdaPrefillWyWmmaBf16LowPKernel, dim3(2 * nhk), dim3(128), 0, nullptr,
                           dq16.ptr, dk16.ptr, dv16.ptr, dld.ptr, db16.ptr, rows, nhk, sc_kda, old_state.ptr, old_y.ptr);
        HIP_CHECK(hipGetLastError());
        LaunchKdaWyTiles<256, true>(dq16.ptr, dk16.ptr, dv16.ptr, dld.ptr, db16.ptr, rows, nhk, sc_kda,
                                    new_state.ptr, new_y.ptr, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        const auto a = old_y.ToHost(), b = new_y.ToHost();
        if (std::memcmp(a.data(), b.data(), a.size() * sizeof(__half)) || old_state.ToHost() != new_state.ToHost()) {
          std::fprintf(stderr, "FAIL: KDA WY output or state bits at T=%d\n", rows);
          std::exit(1);
        }
      }
      std::printf("  KDA WY output and state bits, T=1..70 [PASS]\n");
    }
    {
      std::vector<__half> scales(kwk);
      for (int j = 0; j < kwk; ++j) scales[j] = __float2half(0.75f + 0.02f * float(j % 19));
      DevBuf<__half> suh(scales), ref(Tk * kwk), got(Tk * kwk);
      hipLaunchKernelGGL(Glm5NextExl3InPackedF16Kernel, dim3((Tk * nhk + 7) / 8), dim3(256), 0, nullptr,
                         dout_f16.ptr, suh.ptr, ref.ptr, Tk, kwk);
      const Glm5NextGatePack gate{dg_h.ptr, don.ptr, 1e-5f, true};
      hipLaunchKernelGGL(Glm5NextGatePackKernel, dim3(nhk, (Tk + 3) / 4), dim3(128), 0, nullptr,
                         dy_f16.ptr, suh.ptr, got.ptr, Tk, kwk, gate);
      CheckPrefillBits("KDA GateNorm and WHT pack", ref, got);
    }
    const auto ho32 = dout32.ToHost();
    const auto ho16_f32 = dout16_f32.ToHost();
    const auto ho16_h = dout_f16.ToHost();
    float max_h = 0.0f;
    for (size_t i = 0; i < ho32.size(); ++i) max_h = std::max(max_h, std::fabs(ho32[i] - __half2float(ho16_h[i])));
    const auto hs32 = ds32.ToHost();
    const auto hs16 = ds16.ToHost();
    float max_s = 0.0f;
    for (size_t i = 0; i < hs32.size(); ++i) {
      uint32_t u0 = uint32_t(hs32[i]) << 16, u1 = uint32_t(hs16[i]) << 16;
      float f0, f1;
      std::memcpy(&f0, &u0, sizeof(float));
      std::memcpy(&f1, &u1, sizeof(float));
      max_s = std::max(max_s, std::fabs(f0 - f1));
    }
    char lbl[96];
    std::snprintf(lbl, sizeof(lbl), "v0.44.7 Split-V KDA WY + FP16 qkv/out (T=%d) vs FP32 WY", Tk);
    CheckParity(lbl, std::max(MaxAbsDiff(ho32, ho16_f32), max_h), 2.0e-2f);
    std::snprintf(lbl, sizeof(lbl), "v0.44.7 Split-V KDA recurrent S + conv state (T=%d)", Tk);
    CheckParity(lbl, std::max(max_s, MaxAbsDiff(dcs32.ToHost(), dcs16.ToHost())), 2.5e-2f);
  }

  // 4. MLA/DSA: bank-free AbsorbQ<true> (FP16 mla_q), fused 3-matrix indexer proj (32,128,128),
  //    BQ=2 causal FlashMLA (pos0=30 boundary!), reg-Q sparse FlashMLA, and parallel-scatter DsaTopKSelectBatch!
  {
    // 4a. Fused 3-matrix indexer projection (32, 128, 128) == 3x LinearF16Wmma bit-exact (0.0f)!
    const int T_i = 48, H_i = 256, idx_h = 32, idx_d = 128;
    const auto hx_i = RandVec(rng, size_t(T_i * H_i), -0.5f, 0.5f);
    const auto hw0 = RandVec(rng, size_t(idx_h * H_i), -0.2f, 0.2f);
    const auto hw1 = RandVec(rng, size_t(idx_d * H_i), -0.2f, 0.2f);
    const auto hw2 = RandVec(rng, size_t(idx_d * H_i), -0.2f, 0.2f);
    std::vector<__half> hw0_h(hw0.size()), hw1_h(hw1.size()), hw2_h(hw2.size());
    for (size_t i = 0; i < hw0.size(); ++i) hw0_h[i] = __float2half_rn(hw0[i]);
    for (size_t i = 0; i < hw1.size(); ++i) hw1_h[i] = __float2half_rn(hw1[i]);
    for (size_t i = 0; i < hw2.size(); ++i) hw2_h[i] = __float2half_rn(hw2[i]);
    DevBuf<float> dx_i(hx_i), do0_r(T_i * idx_h), do1_r(T_i * idx_d), do2_r(T_i * idx_d);
    DevBuf<float> do0_f(T_i * idx_h), do1_f(T_i * idx_d), do2_f(T_i * idx_d);
    DevBuf<__half> dw0(hw0_h), dw1(hw1_h), dw2(hw2_h);
    hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, dim3((idx_h + 127) / 128, (T_i + 63) / 64), dim3(256), 0, nullptr,
                       dw0.ptr, dx_i.ptr, T_i, idx_h, H_i, do0_r.ptr);
    hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, dim3((idx_d + 127) / 128, (T_i + 63) / 64), dim3(256), 0, nullptr,
                       dw1.ptr, dx_i.ptr, T_i, idx_d, H_i, do1_r.ptr);
    hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, dim3((idx_d + 127) / 128, (T_i + 63) / 64), dim3(256), 0, nullptr,
                       dw2.ptr, dx_i.ptr, T_i, idx_d, H_i, do2_r.ptr);
    hipLaunchKernelGGL(Glm5NextKdaFgaBProjWmmaF16Kernel, dim3((T_i + 31) / 32), dim3(256), 0, nullptr,
                       dw0.ptr, dw1.ptr, dw2.ptr, dx_i.ptr, T_i, H_i, idx_h, idx_d, idx_d, do0_f.ptr, do1_f.ptr, do2_f.ptr);
    HIP_CHECK(hipDeviceSynchronize());
    const float idx_err = std::max({MaxAbsDiff(do0_r.ToHost(), do0_f.ToHost()),
                                    MaxAbsDiff(do1_r.ToHost(), do1_f.ToHost()),
                                    MaxAbsDiff(do2_r.ToHost(), do2_f.ToHost())});
    CheckParity("v0.44.7 Fused 3-matrix DSA indexer proj (32,128,128) == 3x LinearF16Wmma bit-exact", idx_err, 0.0f);

    // 4b. AbsorbQWmmaBf16<true> (FP16 mla_q) + BQ=2 causal FlashMLA (hitting pos0+q0+1==32 tile edge!) + Reg-Q sparse FlashMLA!
    const int nh = 64, Dq = 64, R = 512, total_kv = 68, pos0 = 30, nq = 35;  // pos0+1+1==32 -> exact nk_0==0 boundary!
    const auto hq32 = RandVec(rng, size_t(nq * nh * Dq), -0.4f, 0.4f);
    std::vector<__half> hq16(hq32.size());
    for (size_t i = 0; i < hq32.size(); ++i) hq16[i] = __float2half_rn(hq32[i]);
    const auto hwuk_f = RandVec(rng, size_t(nh * Dq * R), -0.12f, 0.12f);
    std::vector<__half> hwuk_h(hwuk_f.size());
    for (size_t i = 0; i < hwuk_f.size(); ++i) hwuk_h[i] = __float2half_rn(hwuk_f[i]);
    const auto hckv = RandVec(rng, size_t(total_kv * R), -0.6f, 0.6f);
    std::vector<uint8_t> hkv_fp8(size_t(total_kv * R));
    std::vector<float> hkv_sc(total_kv);
    for (int t = 0; t < total_kv; ++t) {
      QuantizeLatentKvFp8(hckv.data() + size_t(t) * R, R, hkv_fp8.data() + size_t(t) * R, &hkv_sc[t]);
    }
    DevBuf<float> dq32(hq32), dksc(hkv_sc);
    DevBuf<__half> dq16(hq16), dwuk(hwuk_h);
    DevBuf<uint8_t> dkv(hkv_fp8);
    DevBuf<uint16_t> dqabs32(size_t(nq * nh * R)), dqabs16(size_t(nq * nh * R));
    DevBuf<__half> do_exact(size_t(nq * nh * R)), do_bq2(size_t(nq * nh * R)), do_fast_sp(size_t(nq * nh * R)),
        do_exact_sp(size_t(nq * nh * R));

    hipLaunchKernelGGL(Glm5NextMlaAbsorbQWmmaBf16Kernel<false>, dim3(R / 128, (nq + 63) / 64, nh), dim3(256), 0, nullptr,
                       dq32.ptr, dwuk.ptr, nq, nh, Dq, R, dqabs32.ptr);
    hipLaunchKernelGGL(Glm5NextMlaAbsorbQWmmaBf16Kernel<true>, dim3(R / 128, (nq + 63) / 64, nh), dim3(256), 0, nullptr,
                       dq16.ptr, dwuk.ptr, nq, nh, Dq, R, dqabs16.ptr);
    // Exact causal Flash64 vs BQ=2 Fast causal Flash64 (odd nq=35 exercises both paired and trailing single query!).
    hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16Kernel, dim3(nq), dim3(512), 0, nullptr,
                       dqabs32.ptr, dkv.ptr, dksc.ptr, nullptr, nullptr, pos0, nq, 0, Dq, do_exact.ptr);
    hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16FastBq2Kernel, dim3((nq + 1) / 2), dim3(1024), 0, nullptr,
                       dqabs32.ptr, dkv.ptr, dksc.ptr, pos0, nq, Dq, do_bq2.ptr);
    // Vary the last tile from one to four live keys.
    const int sp_k = 36;
    std::vector<int> h_sel(size_t(nq * sp_k)), h_nsel(nq, sp_k);
    for (int q = 0; q < nq; ++q) {
      h_nsel[q] = std::min(pos0 + q + 1, sp_k - (q & 3));
      for (int i = 0; i < h_nsel[q]; ++i) h_sel[size_t(q) * sp_k + i] = (pos0 + q - h_nsel[q] + 1) + i;
    }
    DevBuf<int> dsel(h_sel), dnsel(h_nsel);
    hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16Kernel, dim3(nq), dim3(512), 0, nullptr,
                       dqabs32.ptr, dkv.ptr, dksc.ptr, dsel.ptr, dnsel.ptr, pos0, nq, sp_k, Dq, do_exact_sp.ptr);
    hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16FastKernel, dim3(nq), dim3(512), 0, nullptr,
                       dqabs32.ptr, dkv.ptr, dksc.ptr, dsel.ptr, dnsel.ptr, pos0, nq, sp_k, Dq, do_fast_sp.ptr);
    HIP_CHECK(hipDeviceSynchronize());

    // Compare the packed output bits across a 32-key tile and all partial tails.
    DevBuf<uint16_t> expanded(size_t(total_kv) * R);
    DevBuf<__half> from_bf16(size_t(nq * nh * R));
    hipLaunchKernelGGL(Glm5NextMlaExpandKvKernel, dim3(total_kv), dim3(256), 0, nullptr,
                       dkv.ptr, dksc.ptr, total_kv, expanded.ptr);
    hipLaunchKernelGGL(Glm5NextMlaFlashExpandedKernel, dim3(nq), dim3(512), 0, nullptr,
                       dqabs32.ptr, expanded.ptr, dsel.ptr, dnsel.ptr, nq, sp_k, Dq, from_bf16.ptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto from_expanded = from_bf16.ToHost();
    const auto from_fp8 = do_fast_sp.ToHost();
    CheckParity("Sparse MLA expanded KV bits", std::memcmp(from_expanded.data(), from_fp8.data(),
                from_fp8.size() * sizeof(__half)) == 0 ? 0.0f : 1.0f, 0.0f);

    // A selection batch can cross the causal cutoff. Its leading queries keep all their keys.
    std::vector<int> all_ids(nq * total_kv), lengths(nq);
    for (int q = 0; q < nq; ++q) {
      lengths[q] = pos0 + q + 1;
      std::iota(all_ids.begin() + q * total_kv, all_ids.begin() + q * total_kv + lengths[q], 0);
    }
    DevBuf<int> causal_ids(all_ids), causal_lengths(lengths);
    DevBuf<__half> do_fast_causal(size_t(nq * nh * R));
    hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16FastKernel, dim3(nq), dim3(512), 0, nullptr,
                       dqabs32.ptr, dkv.ptr, dksc.ptr, nullptr, nullptr, pos0, nq, 0, Dq, do_fast_causal.ptr);
    hipLaunchKernelGGL(Glm5NextMlaFlashExpandedKernel, dim3(nq), dim3(512), 0, nullptr,
                       dqabs32.ptr, expanded.ptr, causal_ids.ptr, causal_lengths.ptr, nq, total_kv, Dq, from_bf16.ptr);
    CheckPrefillBits("MLA causal prefix in sparse batch", do_fast_causal, from_bf16);

    const auto hqa32 = dqabs32.ToHost();
    const auto hqa16 = dqabs16.ToHost();
    float max_qa = 0.0f;
    for (size_t i = 0; i < hqa32.size(); ++i) {
      uint32_t u0 = uint32_t(hqa32[i]) << 16, u1 = uint32_t(hqa16[i]) << 16;
      float f0, f1;
      std::memcpy(&f0, &u0, sizeof(float));
      std::memcpy(&f1, &u1, sizeof(float));
      max_qa = std::max(max_qa, std::fabs(f0 - f1));
    }
    CheckParity("v0.44.7 Bank-free AbsorbQWmmaBf16<true> (FP16 mla_q) vs <false>", max_qa, 1.0e-2f);

    const auto hoe = do_exact.ToHost(), hob = do_bq2.ToHost(), hoes = do_exact_sp.ToHost(), hofs = do_fast_sp.ToHost();
    float max_bq2 = 0.0f, max_fsp = 0.0f;
    for (size_t i = 0; i < hoe.size(); ++i) {
      max_bq2 = std::max(max_bq2, std::fabs(__half2float(hoe[i]) - __half2float(hob[i])));
      max_fsp = std::max(max_fsp, std::fabs(__half2float(hoes[i]) - __half2float(hofs[i])));
    }
    CheckParity("v0.44.7 Flash64 BQ=2 Causal (pos0=30, nq=35) vs Exact Flash64F16", max_bq2, 5.0e-3f);
    CheckParity("v0.44.7 Flash64 Reg-Q Fast Sparse vs Exact Flash64F16", max_fsp, 5.0e-3f);

    // 4c. Check both selectors against physical positions, including resumed
    // queries and high-scoring future pools. A sentinel guards every row end.
    static_assert(DsaSelectionStride(2048, 4) == 2052);
    DevBuf<Glm5NextDsaRadixScratch> radix(1);
    HIP_CHECK(hipMemset(radix.ptr, 0, sizeof(Glm5NextDsaRadixScratch)));
    for (int budget : {2048, 7}) {
      constexpr int rows = 8, pool = 4;
      const int stride = DsaSelectionStride(budget, pool);
      int bad = 0;
      for (int past : {0, 2045, 3100, 32765}) {
        const int width = (past + rows) / pool + 2;
        auto scores = RandVec(rng, size_t(rows * width), -5.0f, 5.0f);
        for (int q = 0; q < rows; ++q) {
          float* row = scores.data() + q * width;
          if (q < 4) std::fill(row, row + width, 0.0f);
          std::fill(row + (past + q + 1) / pool, row + width, 10.0f);
        }
        DevBuf<float> d_sc(scores);
        for (bool tail : {true, false}) {
          std::vector<int> expected(size_t(rows * stride), -1), counts(rows);
          DevBuf<int> batch(expected), single(expected), batch_n(rows), single_n(rows);
          hipLaunchKernelGGL(Glm5NextDsaTopKSelectBatchKernel, dim3(rows), dim3(256), 0, nullptr,
                             d_sc.ptr, size_t(width), rows, past, pool, budget, int(tail), stride, batch.ptr, batch_n.ptr);
          for (int q = 0; q < rows; ++q) {
            const int visible = past + q + 1;
            const auto ids = glm5next_test::DsaOracle(scores.data() + q * width, visible, pool, budget, tail);
            counts[q] = static_cast<int>(ids.size());
            std::copy(ids.begin(), ids.end(), expected.begin() + q * stride);
            LaunchGlm5NextDsaTopKSelectImpl(d_sc.ptr + q * width, visible, pool, budget, tail, radix.ptr,
                                            single.ptr + q * stride, single_n.ptr + q, nullptr);
          }
          HIP_CHECK(hipDeviceSynchronize());
          bad += batch.ToHost() != expected || batch_n.ToHost() != counts;
          bad += single.ToHost() != expected || single_n.ToHost() != counts;
        }
      }
      CheckParity("DSA single/batch vs physical positions and row guards", static_cast<float>(bad), 0.0f);
    }
  }
}

}  // namespace

int main() {
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("test_glm5next_gpu_parity on %s (%s)\n", prop.name, prop.gcnArchName);

  std::mt19937 rng(20261209u);
  TestMhcParity(rng);
  TestKdaParity(rng);
  TestMlaDsaFp8Parity(rng);
  TestMoeAndMtpParity(rng);
  TestTextAndMtpEndToEndChain(rng);
  TestVisionTowerEndToEndParity(rng);
  std::mt19937 vision_rng(236);
  TestVisionTowerEndToEndParity(vision_rng, true);
  TestVisionTowerEndToEndParity(vision_rng, true, true);
  TestVisionAttentionGrids();
  TestVisionDenseProjection();
  TestVisionDownsampleCancellation();
  TestVisionSmallProbabilities(16, false);
  TestVisionSmallProbabilities(64, false);
  TestVisionSmallProbabilities(64, true);
  TestSprint4BWmmaPrefillParity(rng);
  TestPlan1DecodeTurboParity(rng);
  TestV0447PrefillTurboParity(rng);
  TestDedupK25(rng);
  TestGroupedMoePipeline(rng);
  TestPrefillProjections(rng);
  TestPrefillProjectionBounds(rng);
  TestHeadScreenNonfiniteBlocks();
  TestHeadScreenManyBlocks();
  TestHeadScreenRows(16);
  TestHeadScreenRows(15);
  TestTargetHead();

  // Mission 5: 8-wave PF=4 WMMA DecodeK6, DraftHeadQ2 build/GEMV/rescore/argmax, batched DSA compress+snap, RestoreVerifyKernel.
  {
    std::printf("--- TestMission5DecodeTurboParity ---\n");
    // Exercise the shortest verify batch and a single padded row against the single-row GEMV.
    {
      const int I_d = 512, O_d = 512, A_d = I_d / 16, B_d = O_d / 16;
      std::vector<uint32_t> h_tiles(size_t(B_d) * A_d * 48u);
      for (auto& w : h_tiles) w = static_cast<uint32_t>(rng());
      std::vector<__half> h_suh(I_d), h_svh(O_d);
      for (int i = 0; i < I_d; ++i) h_suh[i] = __float2half(0.11f + 0.04f * float(i & 7) / 7.0f);
      for (int i = 0; i < O_d; ++i) h_svh[i] = __float2half(0.12f + 0.04f * float(i & 7) / 7.0f);
      const auto h_bias = RandVec(rng, O_d, -0.2f, 0.2f);
      DevBuf<uint32_t> d_tiles(h_tiles);
      DevBuf<__half> d_suh(h_suh), d_svh(h_svh);
      DevBuf<float> d_bias(h_bias);
      for (int M_d : {5, 12, 15, 16}) {
        const auto h_x = RandVec(rng, size_t(M_d) * I_d, -0.4f, 0.4f);
        DevBuf<float> d_x(h_x), d_ref(size_t(M_d) * O_d), d_got(size_t(M_d) * O_d), d_part{static_cast<size_t>(O_d)};
        DevBuf<__half> d_xh(size_t(M_d) * I_d), d_xhp(size_t(M_d) * I_d);
        DevBuf<unsigned> d_done(size_t(O_d / 128));
        HIP_CHECK(hipMemset(d_done.ptr, 0, size_t(O_d / 128) * sizeof(unsigned)));
        hipLaunchKernelGGL(Glm5NextExl3InDirectKernel, dim3((M_d * (I_d / 128) + 7) / 8), dim3(256), 0, nullptr,
                           d_x.ptr, d_suh.ptr, d_xh.ptr, M_d, I_d);
        for (int r = 0; r < M_d; ++r) {
          hipLaunchKernelGGL((Glm5NextExl3FusedGemvKernel<1, false>), dim3(O_d / 128, 1), dim3(256),
                             size_t(A_d * 8) * sizeof(uint32_t), nullptr, d_tiles.ptr, d_suh.ptr, d_svh.ptr, d_bias.ptr,
                             d_x.ptr + size_t(r) * I_d, d_xh.ptr + size_t(r) * I_d, d_part.ptr, d_done.ptr,
                             d_ref.ptr + size_t(r) * O_d, I_d, O_d, O_d, 6, 1);
        }
        hipLaunchKernelGGL(Glm5NextExl3InPackedKernel, dim3((M_d * (I_d / 128) + 7) / 8), dim3(256), 0, nullptr,
                           d_x.ptr, d_suh.ptr, d_xhp.ptr, M_d, I_d);
        hipLaunchKernelGGL((Glm5NextExl3DecodeWmmaKernel<6>), dim3(O_d / 128), dim3(256), 0, nullptr,
                           d_tiles.ptr, d_xhp.ptr, d_svh.ptr, d_bias.ptr, d_got.ptr, I_d, O_d, O_d, M_d);
        HIP_CHECK(hipDeviceSynchronize());
        CheckParity("M5 DecodeWmmaK6 (8-wave PF=4) vs FusedGemv<1>", MaxAbsDiff(d_ref.ToHost(), d_got.ToHost()), 3.0e-3f);
      }
    }

    // 2. DraftHeadQ2 build + Q2 GEMV (zero bank conflict) + top-8 exact K=6 rescore + Q2Argmax (B=1, B=4, H=4096, V=2048)
    {
      const int H_q = 4096, V_q = 2048, A_q = H_q / 16, B_q = V_q / 16;
      std::vector<uint32_t> h_tiles(size_t(B_q) * A_q * 48u);
      for (auto& w : h_tiles) w = static_cast<uint32_t>(rng());
      std::vector<__half> h_suh(H_q), h_svh(V_q);
      for (int i = 0; i < H_q; ++i) h_suh[i] = __float2half(0.08f + 0.03f * float(i & 7) / 7.0f);
      for (int i = 0; i < V_q; ++i) h_svh[i] = __float2half(0.09f + 0.03f * float(i & 7) / 7.0f);
      DevBuf<uint32_t> d_tiles(h_tiles);
      DevBuf<__half> d_suh(h_suh), d_svh(h_svh);
      DevBuf<uint4> d_words(size_t(V_q) * 64u);
      DevBuf<__half> d_scales(size_t(V_q) * 64u);
      hipLaunchKernelGGL(Glm5NextBuildDraftHeadQ2Kernel, dim3(V_q / 128), dim3(256), 0, nullptr,
                         d_tiles.ptr, d_svh.ptr, V_q, d_words.ptr, d_scales.ptr);
      HIP_CHECK(hipDeviceSynchronize());

      for (int B_r : {1, 4}) {
        const auto h_x = RandVec(rng, size_t(B_r) * H_q, -0.35f, 0.35f);
        DevBuf<float> d_x(h_x), d_ref(size_t(B_r) * V_q), d_got(size_t(B_r) * V_q);
        DevBuf<float> d_part(size_t(B_r * kGlm5DraftQ2TopBlocks * 4 * 128 + V_q));
        DevBuf<__half> d_xh(size_t(B_r) * H_q);
        DevBuf<float> d_max(size_t(B_r * (V_q / 128)));
        DevBuf<int> d_chosen(size_t(B_r * kGlm5DraftQ2TopBlocks)), d_id_ref{static_cast<size_t>(B_r)}, d_id_got{static_cast<size_t>(B_r)};
        DevBuf<unsigned> d_done(size_t(std::max(V_q / 128, B_r * kGlm5DraftQ2TopBlocks)));
        HIP_CHECK(hipMemset(d_done.ptr, 0, size_t(std::max(V_q / 128, B_r * kGlm5DraftQ2TopBlocks)) * sizeof(unsigned)));

        hipLaunchKernelGGL(Glm5NextExl3InDirectKernel, dim3((B_r * (H_q / 128) + 7) / 8), dim3(256), 0, nullptr,
                           d_x.ptr, d_suh.ptr, d_xh.ptr, B_r, H_q);
        for (int r = 0; r < B_r; ++r) {
          hipLaunchKernelGGL((Glm5NextExl3FusedGemvKernel<1, false>), dim3(V_q / 128, 1), dim3(256),
                             size_t(A_q * 8) * sizeof(uint32_t), nullptr, d_tiles.ptr, d_suh.ptr, d_svh.ptr, nullptr,
                             d_x.ptr + size_t(r) * H_q, d_xh.ptr + size_t(r) * H_q, d_part.ptr, d_done.ptr,
                             d_ref.ptr + size_t(r) * V_q, H_q, V_q, V_q, 6, 1);
        }
        if (B_r == 1) {
          hipLaunchKernelGGL(Glm5NextDraftQ2GemvKernel<1>, dim3(V_q / 128), dim3(256), size_t(B_r) * 8192u, nullptr,
                             d_words.ptr, d_scales.ptr, d_xh.ptr, V_q, d_got.ptr, d_max.ptr);
        } else {
          hipLaunchKernelGGL(Glm5NextDraftQ2GemvKernel<4>, dim3(V_q / 128), dim3(256), size_t(B_r) * 8192u, nullptr,
                             d_words.ptr, d_scales.ptr, d_xh.ptr, V_q, d_got.ptr, d_max.ptr);
        }
        hipLaunchKernelGGL(Glm5NextDraftQ2TopKBlocksKernel, dim3(B_r), dim3(256), 0, nullptr,
                           d_max.ptr, V_q / 128, d_chosen.ptr);
        hipLaunchKernelGGL(Glm5NextDraftQ2RescoreK6Kernel, dim3(kGlm5DraftQ2TopBlocks, 4, B_r), dim3(256), 2048u, nullptr,
                           d_tiles.ptr, d_svh.ptr, d_xh.ptr, d_chosen.ptr, d_part.ptr, d_done.ptr, d_got.ptr, H_q, V_q);
        hipLaunchKernelGGL(Glm5NextArgmaxRowsKernel, dim3(B_r), dim3(256), 0, nullptr,
                           d_ref.ptr, B_r, V_q, d_id_ref.ptr, nullptr);
        hipLaunchKernelGGL(Glm5NextDraftQ2ArgmaxKernel, dim3(B_r), dim3(256), 0, nullptr,
                           d_got.ptr, d_chosen.ptr, B_r, V_q, d_id_got.ptr, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        const auto h_ref = d_ref.ToHost();
        const auto h_got = d_got.ToHost();
        const auto h_ch = d_chosen.ToHost();
        float max_rescore_err = 0.0f;
        for (int r = 0; r < B_r; ++r) {
          for (int s = 0; s < kGlm5DraftQ2TopBlocks; ++s) {
            const int g = h_ch[r * kGlm5DraftQ2TopBlocks + s];
            for (int c = 0; c < 128; ++c) {
              const size_t idx = size_t(r) * V_q + size_t(g * 128 + c);
              max_rescore_err = std::max(max_rescore_err, std::fabs(h_ref[idx] - h_got[idx]));
            }
          }
        }
        CheckParity("M5 DraftHeadQ2 top-8 rescored blocks vs exact K=6", max_rescore_err, 5.0e-5f);
        const auto ids_ref = d_id_ref.ToHost();
        const auto ids_got = d_id_got.ToHost();
        CheckParity("M5 DraftHeadQ2 argmax == exact K=6", ids_ref == ids_got ? 0.0f : 1.0f, 0.0f);
      }
    }

    // 3. Glm5NextRestoreVerifyKernel byte-exact copy check (multi-op > 64 KiB + < 64 KiB + last_hidden)
    {
      const size_t sz0 = 131072u + 512u, sz1 = 4096u, sz2 = 16384u;
      const size_t total = Align256(sz0) + Align256(sz1);
      std::vector<uint8_t> h_src(total), h_last(sz2);
      for (size_t i = 0; i < total; ++i) h_src[i] = static_cast<uint8_t>(rng() & 0xffu);
      for (size_t i = 0; i < sz2; ++i) h_last[i] = static_cast<uint8_t>(rng() & 0xffu);
      DevBuf<uint8_t> d_rb(h_src), d_d0(sz0), d_d1(sz1), d_lh_src(h_last), d_lh_dst(sz2);
      HIP_CHECK(hipMemset(d_d0.ptr, 0, sz0));
      HIP_CHECK(hipMemset(d_d1.ptr, 0, sz1));
      HIP_CHECK(hipMemset(d_lh_dst.ptr, 0, sz2));
      Glm5NextRestoreVerifyArgs rargs{};
      rargs.n_ops = 2;
      rargs.ops[0] = {d_d0.ptr, 0u, static_cast<uint32_t>(sz0)};
      rargs.ops[1] = {d_d1.ptr, static_cast<uint32_t>(Align256(sz0)), static_cast<uint32_t>(sz1)};
      hipLaunchKernelGGL(Glm5NextRestoreVerifyKernel, dim3(160), dim3(256), 0, nullptr,
                         d_rb.ptr, rargs, reinterpret_cast<const float*>(d_lh_src.ptr),
                         reinterpret_cast<float*>(d_lh_dst.ptr), static_cast<uint32_t>(sz2));
      HIP_CHECK(hipDeviceSynchronize());
      const auto g0 = d_d0.ToHost(), g1 = d_d1.ToHost(), gl = d_lh_dst.ToHost();
      int bad = 0;
      for (size_t i = 0; i < sz0; ++i) bad += (g0[i] != h_src[i]);
      for (size_t i = 0; i < sz1; ++i) bad += (g1[i] != h_src[Align256(sz0) + i]);
      for (size_t i = 0; i < sz2; ++i) bad += (gl[i] != h_last[i]);
      CheckParity("M5 RestoreVerifyKernel byte-exact D2D multi-copy", static_cast<float>(bad), 0.0f);
    }

    // 4. Roofline GEMV kernels: StagB128 K=6 (S=1/2/4 + AR==MTP3 bits), SharedGateUp StagB128,
    //    Coop/Stag DecodeWmma K=6 (M=7,16), and K=25 MoE ArFast / DedupFast (cnt=1..6 + AR==Dedup bits).
    {
      auto rand_u32 = [&](size_t n) {
        std::vector<uint32_t> v(n);
        for (auto& x : v) x = rng();
        return v;
      };
      auto to_f16 = [](const std::vector<float>& v) {
        std::vector<__half> out(v.size());
        for (size_t i = 0; i < v.size(); ++i) out[i] = __float2half(v[i]);
        return out;
      };

      // 4a. StagB128 K=6 (S=1, S=2, S=4) + AR==MTP3 bit-exact check
      struct K6Case { int I, O, S; const char* tag; };
      for (const K6Case& kc : std::vector<K6Case>{
               {1024, 3072, 1, "StagB128 K6 S=1"},
               {1024, 2048, 2, "StagB128 K6 S=2"},
               {1024,  512, 4, "StagB128 K6 S=4"}}) {
        const int I = kc.I, O = kc.O, S = kc.S, A = I / 16, G = O / 128;
        const auto ht = rand_u32(size_t(A) * (O / 16) * 48u);
        const auto hxh = to_f16(RandVec(rng, size_t(4 * I), -0.3f, 0.3f));
        const auto hsv = to_f16(RandVec(rng, size_t(O), -0.5f, 0.5f));
        const auto hbi = RandVec(rng, size_t(O), -0.2f, 0.2f);
        DevBuf<uint32_t> dt(ht);
        DevBuf<__half> dxh(hxh), dsv(hsv);
        DevBuf<float> dbi(hbi), dpart{size_t(4 * S * O)}, dref{size_t(4 * O)}, dgot4{size_t(4 * O)}, dgot1{size_t(O)};
        DevBuf<unsigned> ddone{size_t(G)};
        HIP_CHECK(hipMemset(ddone.ptr, 0, size_t(G) * sizeof(unsigned)));
        const size_t lds4 = size_t(4) * size_t(A / S) * 32u;
        const size_t lds1 = size_t(A / S) * 32u;
        hipLaunchKernelGGL((Glm5NextExl3FusedGemvKernel<4, false>), dim3(G, S), dim3(256), lds4, nullptr,
                           dt.ptr, nullptr, dsv.ptr, dbi.ptr, nullptr, dxh.ptr, dpart.ptr, ddone.ptr, dref.ptr,
                           I, O, O, 6, S);
        const unsigned sg = static_cast<unsigned>(std::min(40, G * S));
        hipLaunchKernelGGL(Glm5NextExl3StagB128K6Kernel<4>, dim3(sg), dim3(256), lds4, nullptr,
                           dt.ptr, dsv.ptr, dbi.ptr, dxh.ptr, dpart.ptr, ddone.ptr, dgot4.ptr, I, O, O, S);
        hipLaunchKernelGGL(Glm5NextExl3StagB128K6Kernel<1>, dim3(sg), dim3(256), lds1, nullptr,
                           dt.ptr, dsv.ptr, dbi.ptr, dxh.ptr, dpart.ptr, ddone.ptr, dgot1.ptr, I, O, O, S);
        HIP_CHECK(hipDeviceSynchronize());
        const auto ref = dref.ToHost(), g4 = dgot4.ToHost(), g1 = dgot1.ToHost();
        CheckParity(kc.tag, MaxAbsDiff(ref, g4), 5.0e-4f);
        CheckParity("StagB128 K6 R=1 == R=4 row0 (bits)",
                    std::memcmp(g1.data(), g4.data(), size_t(O) * sizeof(float)) == 0 ? 0.0f : 1.0f, 0.0f);
      }

      // 4b. SharedGateUp StagB128 K=6 vs baseline + AR==MTP3 bits
      {
        const int I = 1024, O = 512, A = I / 16, G = O / 128;
        const auto htg = rand_u32(size_t(A) * (O / 16) * 48u), htu = rand_u32(size_t(A) * (O / 16) * 48u);
        const auto hsug = to_f16(RandVec(rng, I, -0.5f, 0.5f)), hsuu = to_f16(RandVec(rng, I, -0.5f, 0.5f));
        const auto hsvg = to_f16(RandVec(rng, O, -0.5f, 0.5f)), hsvu = to_f16(RandVec(rng, O, -0.5f, 0.5f));
        const auto hsrc = RandVec(rng, size_t(4 * I), -0.3f, 0.3f);
        DevBuf<uint32_t> dtg(htg), dtu(htu);
        DevBuf<__half> dsug(hsug), dsuu(hsuu), dsvg(hsvg), dsvu(hsvu);
        DevBuf<float> dsrc(hsrc), dpg(size_t(4 * O)), dpu(size_t(4 * O));
        DevBuf<float> drg(size_t(4 * O)), dru(size_t(4 * O)), dgg4(size_t(4 * O)), dgu4(size_t(4 * O));
        DevBuf<float> dgg1{size_t(O)}, dgu1{size_t(O)};
        DevBuf<unsigned> ddone{size_t(2 * G)};
        HIP_CHECK(hipMemset(ddone.ptr, 0, size_t(2 * G) * sizeof(unsigned)));
        const size_t lds4 = size_t(4 * A) * 32u, lds1 = size_t(A) * 32u;
        hipLaunchKernelGGL(Glm5NextSharedGateUpFusedGemvKernel<4>, dim3(G, 1, 2), dim3(256), lds4, nullptr,
                           dtg.ptr, dsug.ptr, dsvg.ptr, dtu.ptr, dsuu.ptr, dsvu.ptr,
                           dsrc.ptr, dpg.ptr, dpu.ptr, ddone.ptr, drg.ptr, dru.ptr, I, O, 6, 6, 1);
        hipLaunchKernelGGL(Glm5NextSharedGateUpStagB128K6Kernel<4>, dim3(2 * G), dim3(256), lds4, nullptr,
                           dtg.ptr, dsug.ptr, dsvg.ptr, dtu.ptr, dsuu.ptr, dsvu.ptr,
                           dsrc.ptr, dgg4.ptr, dgu4.ptr, I, O);
        hipLaunchKernelGGL(Glm5NextSharedGateUpStagB128K6Kernel<1>, dim3(2 * G), dim3(256), lds1, nullptr,
                           dtg.ptr, dsug.ptr, dsvg.ptr, dtu.ptr, dsuu.ptr, dsvu.ptr,
                           dsrc.ptr, dgg1.ptr, dgu1.ptr, I, O);
        HIP_CHECK(hipDeviceSynchronize());
        const auto gg4 = dgg4.ToHost(), gu4 = dgu4.ToHost(), gg1 = dgg1.ToHost(), gu1 = dgu1.ToHost();
        CheckParity("SharedGateUp StagB128 K6 vs base",
                    std::max(MaxAbsDiff(drg.ToHost(), gg4), MaxAbsDiff(dru.ToHost(), gu4)), 5.0e-4f);
        CheckParity("SharedGateUp StagB128 R1==R4 (bits)",
                    (std::memcmp(gg1.data(), gg4.data(), size_t(O) * sizeof(float)) == 0 &&
                     std::memcmp(gu1.data(), gu4.data(), size_t(O) * sizeof(float)) == 0) ? 0.0f : 1.0f, 0.0f);
      }

      // 4c. CoopDecodeWmmaK6 & StagDecodeWmmaK6 (M=7 odd & M=16) vs baseline DecodeWmma<6>
      {
        const int I = 1536, O = 512, A = I / 16, G = O / 128;
        const auto ht = rand_u32(size_t(A) * (O / 16) * 48u);
        const auto hsu = to_f16(RandVec(rng, I, -0.5f, 0.5f)), hsv = to_f16(RandVec(rng, O, -0.5f, 0.5f));
        const auto hbi = RandVec(rng, O, -0.2f, 0.2f);
        const auto hsrc = RandVec(rng, size_t(16 * I), -0.3f, 0.3f);
        DevBuf<uint32_t> dt(ht);
        DevBuf<__half> dsu(hsu), dsv(hsv), dxhp(size_t(16 * I));
        DevBuf<float> dbi(hbi), dsrc(hsrc), dref(size_t(16 * O)), dcoop(size_t(16 * O)), dstag(size_t(16 * O));
        for (int M : {7, 16}) {
          hipLaunchKernelGGL(Glm5NextExl3InPackedKernel, dim3((M * (I / 128) + 7) / 8), dim3(256), 0, nullptr,
                             dsrc.ptr, dsu.ptr, dxhp.ptr, M, I);
          hipLaunchKernelGGL(Glm5NextExl3DecodeWmmaKernel<6>, dim3(G), dim3(256), 0, nullptr,
                             dt.ptr, dxhp.ptr, dsv.ptr, dbi.ptr, dref.ptr, I, O, O, M);
          hipLaunchKernelGGL(Glm5NextExl3CoopDecodeWmmaK6Kernel<true>, dim3(G), dim3(256), 0, nullptr,
                             dt.ptr, dxhp.ptr, dsv.ptr, dbi.ptr, dcoop.ptr, I, O, O, M);
          hipLaunchKernelGGL(Glm5NextExl3StagDecodeWmmaK6Kernel<false>, dim3(G), dim3(256), 0, nullptr,
                             dt.ptr, dxhp.ptr, dsv.ptr, dbi.ptr, dstag.ptr, I, O, O, M);
          HIP_CHECK(hipDeviceSynchronize());
          const auto ref = dref.ToHost(), c = dcoop.ToHost(), s = dstag.ToHost();
          const size_t n = size_t(M * O);
          CheckParity(M == 7 ? "CoopDecodeWmmaK6 M=7 vs base" : "CoopDecodeWmmaK6 M=16 vs base",
                      MaxAbsDiff(std::vector<float>(ref.begin(), ref.begin() + n),
                                 std::vector<float>(c.begin(), c.begin() + n)), 5.0e-4f);
          CheckParity(M == 7 ? "StagDecodeWmmaK6 M=7 vs base" : "StagDecodeWmmaK6 M=16 vs base",
                      MaxAbsDiff(std::vector<float>(ref.begin(), ref.begin() + n),
                                 std::vector<float>(s.begin(), s.begin() + n)), 5.0e-4f);
        }
      }

      // 4d. MoE K=25 ArFast & DedupFast (cnt=1,2,3,4,6 + AR == Dedup bit-exactness!)
      {
        const int I = 512, O = 256, A = I / 16;
        const auto htg0 = rand_u32(size_t(A) * (O / 16) * 20u), htu0 = rand_u32(size_t(A) * (O / 16) * 20u);
        const auto htg1 = rand_u32(size_t(A) * (O / 16) * 20u), htu1 = rand_u32(size_t(A) * (O / 16) * 20u);
        DevBuf<uint32_t> dtg0(htg0), dtu0(htu0), dtg1(htg1), dtu1(htu1);
        Glm5NextDeviceExpert exps[2]{};
        exps[0].gate = {I, O, 25, dtg0.ptr, nullptr, nullptr, nullptr, nullptr};
        exps[0].up = {I, O, 25, dtu0.ptr, nullptr, nullptr, nullptr, nullptr};
        exps[0].down = {I, O, 25, dtg0.ptr, nullptr, nullptr, nullptr, nullptr};
        exps[1].gate = {I, O, 25, dtg1.ptr, nullptr, nullptr, nullptr, nullptr};
        exps[1].up = {I, O, 25, dtu1.ptr, nullptr, nullptr, nullptr, nullptr};
        exps[1].down = {I, O, 25, dtg1.ptr, nullptr, nullptr, nullptr, nullptr};
        DevBuf<Glm5NextDeviceExpert> d_exps(std::vector<Glm5NextDeviceExpert>{exps[0], exps[1]});
        const int T_b = 7;
        const std::vector<int> h_ids = {0, 1, 0, 0, 0, 0, 0};  // e=0 has cnt=6 (>4!), e=1 has cnt=1!
        const auto hxg = to_f16(RandVec(rng, size_t(T_b * I), -0.4f, 0.4f));
        const auto hxu = to_f16(RandVec(rng, size_t(T_b * I), -0.4f, 0.4f));
        DevBuf<int> dids(h_ids), dnu(1);
        DevBuf<__half> dxg(hxg), dxu(hxu);
        DevBuf<float> dpg_ref(size_t(T_b * O)), dpu_ref(size_t(T_b * O));
        DevBuf<float> dpg_ar(size_t(T_b * O)), dpu_ar(size_t(T_b * O));
        DevBuf<float> dpg_dd(size_t(T_b * O)), dpu_dd(size_t(T_b * O));
        DevBuf<float> dpd_ar(size_t(T_b * O)), dpd_dd(size_t(T_b * O));
        DevBuf<Glm5NextMoeDedupBucket> dbkts(kGlm5NextMoeDedupMaxBuckets);
        hipLaunchKernelGGL(Glm5NextMoeDedupSmallBatchKernel, dim3(1), dim3(256), 0, nullptr,
                           dids.ptr, T_b, dbkts.ptr, dnu.ptr);
        hipLaunchKernelGGL((Glm5NextMoeDedupHalfGemvKernel<8, true>), dim3(2 * (O / 128), T_b, 1), dim3(256), 0, nullptr,
                           d_exps.ptr, dbkts.ptr, dnu.ptr, dxg.ptr, dxu.ptr, dpg_ref.ptr, dpu_ref.ptr, I, O, 0, 1);
        hipLaunchKernelGGL(Glm5NextMoeK25ArFastKernel, dim3(16), dim3(256), 0, nullptr,
                           d_exps.ptr, dids.ptr, T_b, dxg.ptr, dxu.ptr, dpg_ar.ptr, dpu_ar.ptr, I, O, 0);
        hipLaunchKernelGGL(Glm5NextMoeK25DedupFastKernel, dim3(16), dim3(256), 0, nullptr,
                           d_exps.ptr, dbkts.ptr, dnu.ptr, dxg.ptr, dxu.ptr, dpg_dd.ptr, dpu_dd.ptr, I, O, 0);
        hipLaunchKernelGGL(Glm5NextMoeK25ArFastKernel, dim3(16), dim3(256), 0, nullptr,
                           d_exps.ptr, dids.ptr, T_b, dxg.ptr, dxg.ptr, dpd_ar.ptr, dpd_ar.ptr, I, O, 1);
        hipLaunchKernelGGL(Glm5NextMoeK25DedupFastKernel, dim3(16), dim3(256), 0, nullptr,
                           d_exps.ptr, dbkts.ptr, dnu.ptr, dxg.ptr, dxg.ptr, dpd_dd.ptr, dpd_dd.ptr, I, O, 1);
        HIP_CHECK(hipDeviceSynchronize());
        const auto rg = dpg_ref.ToHost(), ru = dpu_ref.ToHost();
        const auto ag = dpg_ar.ToHost(), au = dpu_ar.ToHost(), dg = dpg_dd.ToHost(), du = dpu_dd.ToHost();
        const auto ad = dpd_ar.ToHost(), dd = dpd_dd.ToHost();
        CheckParity("MoeK25 DedupFast gu (cnt=1,6) vs base",
                    std::max(MaxAbsDiff(rg, dg), MaxAbsDiff(ru, du)), 5.0e-4f);
        CheckParity("MoeK25 ArFast == DedupFast gu (bits)",
                    (std::memcmp(ag.data(), dg.data(), ag.size() * sizeof(float)) == 0 &&
                     std::memcmp(au.data(), du.data(), au.size() * sizeof(float)) == 0) ? 0.0f : 1.0f, 0.0f);
        CheckParity("MoeK25 ArFast == DedupFast dn (bits)",
                    std::memcmp(ad.data(), dd.data(), ad.size() * sizeof(float)) == 0 ? 0.0f : 1.0f, 0.0f);
        CheckParity("MoeK25 DedupFast dn == base (bits)",
                    std::memcmp(rg.data(), dd.data(), rg.size() * sizeof(float)) == 0 ? 0.0f : 1.0f, 0.0f);
      }

      // 4e. Integer K=2/3/4 unlock: grouped WMMA (4W64 + 8W128 + IntKernel), IntArFast == IntDedupFast (bits),
      //     and full RunMoeSublayerGpu prefill (T=16, 64, 256) + mixed-K decode (T=1 == T=4 bits) parity!
      {
        // (i) Grouped WMMA Int4W64 + Int8W128 vs IntKernel (RM=2 independent reference) across all RM boundaries.
        constexpr int Iw = 384, Ow = 256;
        const std::vector<int> counts{1, 15, 16, 17, 32, 48, 64, 65, 80, 96, 112, 128, 129, 185, 256, 277};
        for (int k : {2, 3, 4}) {
          std::vector<uint32_t> tiles(size_t(Iw / 16) * (Ow / 16) * crucible::TileDwords(k));
          for (auto& word : tiles) word = rng();
          std::fill_n(tiles.begin(), crucible::TileDwords(k), 0u);
          std::fill_n(tiles.end() - crucible::TileDwords(k), crucible::TileDwords(k), ~0u);
          DevBuf<uint32_t> dw(tiles);
          DevBuf<__half> dsc(std::vector<__half>(Ow, __float2half(-0.25f)));
          Glm5NextDeviceExpert expert{};
          expert.gate = {Iw, Ow, k, dw.ptr, nullptr, dsc.ptr, nullptr, nullptr};
          DevBuf<Glm5NextDeviceExpert> experts(std::vector<Glm5NextDeviceExpert>{expert});
          std::vector<Glm5NextMoeWmmaTask> all_tasks;
          int rows = 0;
          for (int count : counts) {
            for (int m = 0; m < count; m += kGlm5NextMoeTaskRowSpan) {
              for (int b = 0; b < Ow / 16; b += 8) all_tasks.push_back({0, rows, count, m, b});
            }
            rows += count;
          }
          std::vector<__half> hx(size_t(rows) * Iw);
          for (auto& v : hx) v = __float2half(float(int(rng() % 2049) - 1024) / 1024.0f);
          DevBuf<__half> dpacked(hx), dexp(size_t(rows) * Ow), dgot(size_t(rows) * Ow);
          DevBuf<Glm5NextMoeWmmaTask> dtasks(all_tasks);
          DevBuf<int> dcnt(std::vector<int>{int(all_tasks.size())});
          HIP_CHECK(hipMemset(dexp.ptr, 0xff, size_t(rows) * Ow * sizeof(__half)));
          HIP_CHECK(hipMemset(dgot.ptr, 0xff, size_t(rows) * Ow * sizeof(__half)));
          hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaIntKernel, dim3(all_tasks.size()), dim3(128), 0, nullptr,
                             experts.ptr, dtasks.ptr, dcnt.ptr, dpacked.ptr, dexp.ptr, Iw, Ow, 0, 2);
          if (k == 2) {
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaInt4W64Kernel<2>, dim3(all_tasks.size()), dim3(128), 0, nullptr,
                               experts.ptr, dtasks.ptr, dcnt.ptr, dpacked.ptr, dgot.ptr, Iw, Ow, 0);
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaInt8W128Kernel<2>, dim3(all_tasks.size()), dim3(256), 0, nullptr,
                               experts.ptr, dtasks.ptr, dcnt.ptr, dpacked.ptr, dgot.ptr, Iw, Ow, 0);
          } else if (k == 3) {
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaInt4W64Kernel<3>, dim3(all_tasks.size()), dim3(128), 0, nullptr,
                               experts.ptr, dtasks.ptr, dcnt.ptr, dpacked.ptr, dgot.ptr, Iw, Ow, 0);
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaInt8W128Kernel<3>, dim3(all_tasks.size()), dim3(256), 0, nullptr,
                               experts.ptr, dtasks.ptr, dcnt.ptr, dpacked.ptr, dgot.ptr, Iw, Ow, 0);
          } else {
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaInt4W64Kernel<4>, dim3(all_tasks.size()), dim3(128), 0, nullptr,
                               experts.ptr, dtasks.ptr, dcnt.ptr, dpacked.ptr, dgot.ptr, Iw, Ow, 0);
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaInt8W128Kernel<4>, dim3(all_tasks.size()), dim3(256), 0, nullptr,
                               experts.ptr, dtasks.ptr, dcnt.ptr, dpacked.ptr, dgot.ptr, Iw, Ow, 0);
          }
          HIP_CHECK(hipDeviceSynchronize());
          const auto a = dexp.ToHost(), b = dgot.ToHost();
          char lbl[96];
          std::snprintf(lbl, sizeof(lbl), "MoeInt K=%d 4W64+8W128 == IntKernel RM=2 (bits)", k);
          CheckParity(lbl, std::memcmp(a.data(), b.data(), a.size() * sizeof(__half)) == 0 ? 0.0f : 1.0f, 0.0f);
        }

        // (ii) IntArFast<K> & IntDedupFast<K> (K=2,3,4; cnt=1,2,3,4,6; I=256 n_chunks=1 and I=512 n_chunks=2)
        //      vs baseline DedupIntGemv + bit-exact ArFast == DedupFast!
        for (int k : {2, 3, 4}) {
          for (const std::pair<int, int>& shp : std::vector<std::pair<int, int>>{{256, 128}, {512, 256}}) {
            const int I = shp.first, O = shp.second, A = I / 16;
            const size_t tw = size_t(A) * (O / 16) * crucible::TileDwords(k);
            std::deque<DevBuf<uint32_t>> dtg, dtu;
            std::vector<Glm5NextDeviceExpert> exps(4);
            for (int e = 0; e < 4; ++e) {
              auto hg = rand_u32(tw), hu = rand_u32(tw);
              if (e == 0) {
                std::fill_n(hg.begin(), crucible::TileDwords(k), 0u);
                std::fill_n(hu.end() - crucible::TileDwords(k), crucible::TileDwords(k), ~0u);
              }
              dtg.emplace_back(hg);
              dtu.emplace_back(hu);
            }
            for (int e = 0; e < 4; ++e) {
              exps[e].gate = {I, O, k, dtg[e].ptr, nullptr, nullptr, nullptr, nullptr};
              exps[e].up = {I, O, k, dtu[e].ptr, nullptr, nullptr, nullptr, nullptr};
              exps[e].down = {I, O, k, dtg[e].ptr, nullptr, nullptr, nullptr, nullptr};
            }
            DevBuf<Glm5NextDeviceExpert> d_exps(exps);
            // Covers cnt=1 (e=0), cnt=2 (e=1), cnt=3 (e=2), cnt=6 (>4 multi-pass: 4+2, e=3)!
            const std::vector<int> h_ids = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3};
            const int T_b = static_cast<int>(h_ids.size());
            const auto hxg = to_f16(RandVec(rng, size_t(T_b * I), -0.4f, 0.4f));
            const auto hxu = to_f16(RandVec(rng, size_t(T_b * I), -0.4f, 0.4f));
            DevBuf<int> dids(h_ids), dnu(1);
            DevBuf<__half> dxg(hxg), dxu(hxu);
            DevBuf<float> dpg_ref(size_t(T_b * O)), dpu_ref(size_t(T_b * O));
            DevBuf<float> dpg_ar(size_t(T_b * O)), dpu_ar(size_t(T_b * O));
            DevBuf<float> dpg_dd(size_t(T_b * O)), dpu_dd(size_t(T_b * O));
            DevBuf<float> dpd_ar(size_t(T_b * O)), dpd_dd(size_t(T_b * O));
            DevBuf<Glm5NextMoeDedupBucket> dbkts(kGlm5NextMoeDedupMaxBuckets);
            const size_t lds_int = size_t(4) * size_t(A) * 8u * sizeof(uint32_t);
            hipLaunchKernelGGL(Glm5NextMoeDedupSmallBatchKernel, dim3(1), dim3(256), 0, nullptr,
                               dids.ptr, T_b, dbkts.ptr, dnu.ptr);
            hipLaunchKernelGGL(Glm5NextMoeDedupIntGemvKernel, dim3(2 * (O / 128), T_b, 1), dim3(256), lds_int, nullptr,
                               d_exps.ptr, dbkts.ptr, dnu.ptr, dxg.ptr, dxu.ptr, dpg_ref.ptr, dpu_ref.ptr, I, O, 0, 1, 2);
            auto launch_pair = [&](auto k_tag) {
              constexpr int kVal = decltype(k_tag)::value;
              hipLaunchKernelGGL(Glm5NextMoeIntArFastKernel<kVal>, dim3(16), dim3(256), 0, nullptr,
                                 d_exps.ptr, dids.ptr, T_b, dxg.ptr, dxu.ptr, dpg_ar.ptr, dpu_ar.ptr, I, O, 0);
              hipLaunchKernelGGL(Glm5NextMoeIntDedupFastKernel<kVal>, dim3(16), dim3(256), 0, nullptr,
                                 d_exps.ptr, dbkts.ptr, dnu.ptr, dxg.ptr, dxu.ptr, dpg_dd.ptr, dpu_dd.ptr, I, O, 0);
              hipLaunchKernelGGL(Glm5NextMoeIntArFastKernel<kVal>, dim3(16), dim3(256), 0, nullptr,
                                 d_exps.ptr, dids.ptr, T_b, dxg.ptr, dxg.ptr, dpd_ar.ptr, dpd_ar.ptr, I, O, 1);
              hipLaunchKernelGGL(Glm5NextMoeIntDedupFastKernel<kVal>, dim3(16), dim3(256), 0, nullptr,
                                 d_exps.ptr, dbkts.ptr, dnu.ptr, dxg.ptr, dxg.ptr, dpd_dd.ptr, dpd_dd.ptr, I, O, 1);
            };
            if (k == 2) launch_pair(std::integral_constant<int, 2>{});
            else if (k == 3) launch_pair(std::integral_constant<int, 3>{});
            else launch_pair(std::integral_constant<int, 4>{});
            HIP_CHECK(hipDeviceSynchronize());
            const auto rg = dpg_ref.ToHost(), ru = dpu_ref.ToHost();
            const auto ag = dpg_ar.ToHost(), au = dpu_ar.ToHost(), dg = dpg_dd.ToHost(), du = dpu_dd.ToHost();
            const auto ad = dpd_ar.ToHost(), dd = dpd_dd.ToHost();
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "MoeInt K=%d (%dx%d) DedupFast gu vs base", k, I, O);
            CheckParity(lbl, std::max(MaxAbsDiff(rg, dg), MaxAbsDiff(ru, du)), 5.0e-4f);
            std::snprintf(lbl, sizeof(lbl), "MoeInt K=%d (%dx%d) DedupFast dn vs base", k, I, O);
            CheckParity(lbl, MaxAbsDiff(rg, dd), 5.0e-4f);
            std::snprintf(lbl, sizeof(lbl), "MoeInt K=%d (%dx%d) ArFast == DedupFast gu (bits)", k, I, O);
            CheckParity(lbl,
                        (std::memcmp(ag.data(), dg.data(), ag.size() * sizeof(float)) == 0 &&
                         std::memcmp(au.data(), du.data(), au.size() * sizeof(float)) == 0) ? 0.0f : 1.0f,
                        0.0f);
            std::snprintf(lbl, sizeof(lbl), "MoeInt K=%d (%dx%d) ArFast == DedupFast dn (bits)", k, I, O);
            CheckParity(lbl, std::memcmp(ad.data(), dd.data(), ad.size() * sizeof(float)) == 0 ? 0.0f : 1.0f, 0.0f);
          }
        }

        // (iii) End-to-end RunMoeSublayerGpu for pure K=2, pure K=3, and mixed (K=2, K=3, K=4, K=25, K=6)
        //       at prefill T={16, 64, 256} (WMMA vs exact_decode=true) AND decode T=1 == T=4 (bits)!
        {
          Glm5NextConfig mcfg;
          mcfg.geom = kGlm5NextTiny;
          mcfg.geom.hidden_size = 512;
          mcfg.geom.intermediate_size = 512;
          mcfg.geom.moe_intermediate_size = 512;
          mcfg.geom.n_routed_experts = 8;
          mcfg.geom.num_experts_per_tok = 4;
          mcfg.geom.n_shared_experts = 0;
          mcfg.geom.num_hidden_layers = 4;
          mcfg.geom.first_k_dense_replace = 0;
          mcfg.geom.num_nextn_predict_layers = 0;
          mcfg.geom.max_position_embeddings = 512;
          mcfg.layer_types = mcfg.geom.DefaultLayerTypes();
          mcfg.mlp_layer_types = mcfg.geom.DefaultMlpTypes();
          const int Hm = mcfg.geom.hidden_size, Im = mcfg.geom.moe_intermediate_size, Em = mcfg.geom.n_routed_experts;
          Glm5NextDeviceWorkspace ws_m(mcfg, 256, 512, 32, 4);

          const auto hrw = to_f16(RandVec(rng, size_t(Em * Hm), -0.3f, 0.3f));
          const auto hcb = RandVec(rng, size_t(Em), -0.1f, 0.1f);
          const auto hsu = to_f16(RandVec(rng, size_t(Hm), 0.1f, 0.2f));
          const auto hsv = to_f16(RandVec(rng, size_t(Im), 0.1f, 0.2f));
          DevBuf<__half> drw(hrw), dsu(hsu), dsv(hsv);
          DevBuf<float> dcb(hcb);

          struct ProjK { int g, u, d; };
          struct LayerSpec { const char* name; std::vector<ProjK> ks; };
          const std::vector<LayerSpec> specs = {
              {"pure_K2", {{2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}}},
              {"pure_K3", {{3, 3, 3}, {3, 3, 3}, {3, 3, 3}, {3, 3, 3}, {3, 3, 3}, {3, 3, 3}, {3, 3, 3}, {3, 3, 3}}},
              {"mixed_K2_K3_K4_K25_K6",
               {{2, 2, 2}, {3, 3, 3}, {4, 4, 4}, {25, 25, 25}, {6, 6, 6}, {2, 2, 2}, {3, 3, 3}, {25, 25, 25}}},
              {"mismatched_proj_K",
               {{2, 3, 25}, {3, 25, 2}, {25, 6, 3}, {4, 2, 6}, {6, 4, 2}, {2, 25, 4}, {3, 2, 3}, {25, 3, 25}}},
          };
          for (const auto& sp : specs) {
            std::deque<DevBuf<uint32_t>> dtg, dtu, dtd;
            Glm5NextDeviceMoeWeights moe{};
            moe.router_w_f16 = drw.ptr;
            moe.correction_bias = dcb.ptr;
            moe.has_shared = false;
            moe.all_experts_exl3 = true;
            moe.experts.resize(size_t(Em));
            for (int e = 0; e < Em; ++e) {
              const ProjK ek = sp.ks[size_t(e)];
              dtg.emplace_back(rand_u32(size_t(Hm / 16) * (Im / 16) * crucible::TileDwords(ek.g)));
              dtu.emplace_back(rand_u32(size_t(Hm / 16) * (Im / 16) * crucible::TileDwords(ek.u)));
              dtd.emplace_back(rand_u32(size_t(Im / 16) * (Hm / 16) * crucible::TileDwords(ek.d)));
              for (int pk : {ek.g, ek.u, ek.d}) {
                if (crucible::HalfDecodeK(pk)) moe.has_half_experts = true;
                else moe.has_int_experts = true;
              }
            }
            for (int e = 0; e < Em; ++e) {
              const ProjK ek = sp.ks[size_t(e)];
              moe.experts[size_t(e)].gate = {Hm, Im, ek.g, dtg[size_t(e)].ptr, dsu.ptr, dsv.ptr, nullptr, nullptr};
              moe.experts[size_t(e)].up = {Hm, Im, ek.u, dtu[size_t(e)].ptr, dsu.ptr, dsv.ptr, nullptr, nullptr};
              moe.experts[size_t(e)].down = {Im, Hm, ek.d, dtd[size_t(e)].ptr, dsv.ptr, dsu.ptr, nullptr, nullptr};
            }
            DevBuf<Glm5NextDeviceExpert> dexps(moe.experts);
            moe.d_experts = dexps.ptr;

            // Prefill shapes T = 16, 64, 256: path 3a (WMMA) vs exact_decode=true (GEMV reference)!
            for (int Tp : {16, 64, 256}) {
              const auto hin = RandVec(rng, size_t(Tp * Hm), -0.35f, 0.35f);
              DevBuf<float> din(hin), dout_wmma(size_t(Tp * Hm)), dout_ref(size_t(Tp * Hm));
              detail::RunMoeSublayerGpu(mcfg.geom, moe, din.ptr, Tp, dout_wmma.ptr, ws_m, nullptr, false);
              detail::RunMoeSublayerGpu(mcfg.geom, moe, din.ptr, Tp, dout_ref.ptr, ws_m, nullptr, true);
              HIP_CHECK(hipDeviceSynchronize());
              char lbl[96];
              std::snprintf(lbl, sizeof(lbl), "RunMoeSublayerGpu %s prefill T=%d WMMA vs exact", sp.name, Tp);
              CheckParity(lbl, MaxAbsDiff(dout_ref.ToHost(), dout_wmma.ToHost()), 1.5e-2f);
            }

            // Decode T=1 (AR) vs T=4 (Dedup): 100% bit-identical across all 4 token rows!
            {
              const int Td = 4;
              const auto hin = RandVec(rng, size_t(Td * Hm), -0.35f, 0.35f);
              DevBuf<float> din(hin), dout_d4(size_t(Td * Hm)), dout_ar(size_t(Td * Hm));
              detail::RunMoeSublayerGpu(mcfg.geom, moe, din.ptr, Td, dout_d4.ptr, ws_m, nullptr, true);
              for (int t = 0; t < Td; ++t) {
                detail::RunMoeSublayerGpu(mcfg.geom, moe, din.ptr + size_t(t) * Hm, 1,
                                          dout_ar.ptr + size_t(t) * Hm, ws_m, nullptr, true);
              }
              HIP_CHECK(hipDeviceSynchronize());
              const auto h4 = dout_d4.ToHost(), h1 = dout_ar.ToHost();
              char lbl[96];
              std::snprintf(lbl, sizeof(lbl), "RunMoeSublayerGpu %s decode T=1 == T=4 (bits)", sp.name);
              CheckParity(lbl, std::memcmp(h1.data(), h4.data(), h1.size() * sizeof(float)) == 0 ? 0.0f : 1.0f, 0.0f);
            }
          }

          // (iv) Standalone EXL3 K=2 prefill WMMA (Glm5NextExl3PrefillGemmKernel) vs exact_decode=true
          //      across full (M=32) and partial-tile (M=33) shapes.
          for (int Ml : {32, 33}) {
            const int Il = 512, Ol = 512;
            const auto ht = rand_u32(size_t(Il / 16) * (Ol / 16) * crucible::TileDwords(2));
            const auto hx = RandVec(rng, size_t(Ml * Il), -0.35f, 0.35f);
            DevBuf<uint32_t> dt(ht);
            DevBuf<float> dx(hx), dy_wmma(size_t(Ml * Ol)), dy_exact(size_t(Ml * Ol));
            Glm5NextLinearRef lin_k2{Il, Ol, 2, dt.ptr, dsu.ptr, dsv.ptr, nullptr, nullptr};
            LaunchGlm5NextLinear(lin_k2, dx.ptr, Ml, Ol, dy_wmma.ptr, ws_m.exl3, nullptr, /*exact_decode=*/false);
            LaunchGlm5NextLinear(lin_k2, dx.ptr, Ml, Ol, dy_exact.ptr, ws_m.exl3, nullptr, /*exact_decode=*/true);
            HIP_CHECK(hipDeviceSynchronize());
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "LaunchGlm5NextLinear K=2 prefill M=%d WMMA vs exact", Ml);
            CheckParity(lbl, MaxAbsDiff(dy_exact.ToHost(), dy_wmma.ToHost()), 3.0e-3f);
          }

          // (v) v0.44.26 breakthrough kernels: LDS FP16 linear, Triple LDS (nh=64 & nh=0), KDA FbGb LDS-128,
          //     mHC S=8 Fast + Split PostResUpdate, Dev-pos 8-warp DSA scoring, Shared-KV Split-K 64-Head WMMA MLA,
          //     and KDA S_after_0 + replay rollback across k=15!
          {
            // (a) Glm5NextLinearBiasF16LdsKernel (with & without bias, T=1..16, 0-ULP across T=1 vs T=16!).
            const int H_l = 4096, O_l = 288;
            const auto hw_l = to_f16(RandVec(rng, size_t(O_l * H_l), -0.25f, 0.25f));
            const auto hb_l = RandVec(rng, size_t(O_l), -0.2f, 0.2f);
            const auto hx_l = RandVec(rng, size_t(16 * H_l), -0.35f, 0.35f);
            DevBuf<__half> dw_l(hw_l);
            DevBuf<float> db_l(hb_l), dx_l(hx_l), dy_ref_l(size_t(16 * O_l)), dy_lds_l(size_t(16 * O_l)),
                dy_t1_l(size_t(16 * O_l));
            for (int Tl : {1, 4, 8, 12, 16}) {
              hipLaunchKernelGGL(Glm5NextLinearBiasF16Kernel,
                                 dim3(static_cast<unsigned>((O_l + 7) / 8), static_cast<unsigned>((Tl + 3) / 4)),
                                 dim3(256), 0, nullptr, dw_l.ptr, db_l.ptr, dx_l.ptr, Tl, O_l, H_l, dy_ref_l.ptr);
              LaunchGlm5NextLinearF16Impl(dw_l.ptr, db_l.ptr, dx_l.ptr, Tl, O_l, H_l, dy_lds_l.ptr, nullptr, true);
              HIP_CHECK(hipDeviceSynchronize());
              auto r = dy_ref_l.ToHost(), g = dy_lds_l.ToHost();
              r.resize(size_t(Tl * O_l));
              g.resize(size_t(Tl * O_l));
              char lbl[96];
              std::snprintf(lbl, sizeof(lbl), "LinearBiasF16Lds T=%d vs F16Kernel", Tl);
              CheckParity(lbl, MaxAbsDiff(r, g), 5.0e-5f);
            }
            for (int t = 0; t < 16; ++t) {
              LaunchGlm5NextLinearF16Impl(dw_l.ptr, db_l.ptr, dx_l.ptr + size_t(t) * H_l, 1, O_l, H_l,
                                          dy_t1_l.ptr + size_t(t) * O_l, nullptr, true);
            }
            HIP_CHECK(hipDeviceSynchronize());
            const auto h16 = dy_lds_l.ToHost(), h1 = dy_t1_l.ToHost();
            CheckParity("LinearBiasF16Lds T=1 == T=16 (bits)",
                        std::memcmp(h1.data(), h16.data(), h1.size() * sizeof(float)) == 0 ? 0.0f : 1.0f, 0.0f);

            // (b) LaunchGlm5NextTripleF16Lds (nh=64 KDA & nh=0 MLA 2-matrix, T=1..16, 0-ULP T=1==T=16).
            const int f_r = 128, g_r = 128;
            const auto hwb = to_f16(RandVec(rng, size_t(64 * H_l), -0.25f, 0.25f));
            const auto hwf = to_f16(RandVec(rng, size_t(f_r * H_l), -0.25f, 0.25f));
            const auto hwg = to_f16(RandVec(rng, size_t(g_r * H_l), -0.25f, 0.25f));
            DevBuf<__half> dwb(hwb), dwf(hwf), dwg(hwg);
            DevBuf<float> dob_r(size_t(16 * 64)), dof_r(size_t(16 * f_r)), dog_r(size_t(16 * g_r));
            DevBuf<float> dob_g(size_t(16 * 64)), dof_g(size_t(16 * f_r)), dog_g(size_t(16 * g_r));
            DevBuf<float> dob_1(size_t(16 * 64)), dof_1(size_t(16 * f_r)), dog_1(size_t(16 * g_r));
            for (int nh_c : {64, 0}) {
              const int tot_o = nh_c + f_r + g_r;
              hipLaunchKernelGGL(Glm5NextKdaFgaBProjF16Kernel,
                                 dim3(static_cast<unsigned>((tot_o + 7) / 8), 4u), dim3(256), 0, nullptr,
                                 nh_c ? dwb.ptr : nullptr, dwf.ptr, dwg.ptr, dx_l.ptr, 16, H_l, nh_c, f_r, g_r,
                                 dob_r.ptr, dof_r.ptr, dog_r.ptr);
              LaunchGlm5NextTripleF16Lds(nh_c ? dwb.ptr : nullptr, dwf.ptr, dwg.ptr, dx_l.ptr, 16, H_l, nh_c, f_r, g_r,
                                         dob_g.ptr, dof_g.ptr, dog_g.ptr, nullptr);
              for (int t = 0; t < 16; ++t) {
                LaunchGlm5NextTripleF16Lds(nh_c ? dwb.ptr : nullptr, dwf.ptr, dwg.ptr, dx_l.ptr + size_t(t) * H_l, 1,
                                           H_l, nh_c, f_r, g_r, dob_1.ptr + size_t(t) * 64, dof_1.ptr + size_t(t) * f_r,
                                           dog_1.ptr + size_t(t) * g_r, nullptr);
              }
              HIP_CHECK(hipDeviceSynchronize());
              const float err = std::max({nh_c ? MaxAbsDiff(dob_r.ToHost(), dob_g.ToHost()) : 0.0f,
                                          MaxAbsDiff(dof_r.ToHost(), dof_g.ToHost()),
                                          MaxAbsDiff(dog_r.ToHost(), dog_g.ToHost())});
              CheckParity(nh_c ? "TripleF16Lds nh=64 vs ref" : "TripleF16Lds nh=0 vs ref", err, 5.0e-5f);
              const auto f16v = dof_g.ToHost(), f1v = dof_1.ToHost();
              CheckParity(nh_c ? "TripleF16Lds nh=64 T=1==T=16 (bits)" : "TripleF16Lds nh=0 T=1==T=16 (bits)",
                          std::memcmp(f16v.data(), f1v.data(), f16v.size() * sizeof(float)) == 0 ? 0.0f : 1.0f, 0.0f);
            }

            // (c) LaunchGlm5NextKdaFbGbFast (Lds128Kernel, rank=128, nh=4, hd=128, T=1..16).
            const int nh_k = 4, hd_k = 128, kw_k = nh_k * hd_k;
            const auto hfb = to_f16(RandVec(rng, size_t(kw_k * 128), -0.25f, 0.25f));
            const auto hgb = to_f16(RandVec(rng, size_t(kw_k * 128), -0.25f, 0.25f));
            const auto hfa = RandVec(rng, size_t(16 * 128), -0.35f, 0.35f);
            const auto hga = RandVec(rng, size_t(16 * 128), -0.35f, 0.35f);
            const auto halog = RandVec(rng, size_t(nh_k), -0.5f, 0.5f);
            const auto hdtb = RandVec(rng, size_t(kw_k), -0.2f, 0.2f);
            DevBuf<__half> dfb(hfb), dgb(hgb);
            DevBuf<float> dfa(hfa), dga(hga), dalog(halog), ddtb(hdtb);
            DevBuf<float> dld_r(size_t(16 * kw_k)), dg_r(size_t(16 * kw_k)), dld_g(size_t(16 * kw_k)),
                dg_g(size_t(16 * kw_k)), dld_1(size_t(16 * kw_k)), dg_1(size_t(16 * kw_k));
            hipLaunchKernelGGL(Glm5NextKdaFbGbLogDecayF16Batch16Kernel, dim3(static_cast<unsigned>((2 * kw_k + 7) / 8), 1u),
                               dim3(256), 0, nullptr, dfb.ptr, dfa.ptr, dgb.ptr, dga.ptr, dalog.ptr, ddtb.ptr, 16, 128,
                               128, nh_k, hd_k, 0, -5.0f, dld_r.ptr, dg_r.ptr);
            LaunchGlm5NextKdaFbGbFast(dfb.ptr, dfa.ptr, dgb.ptr, dga.ptr, dalog.ptr, ddtb.ptr, 16, 128, 128, nh_k, hd_k,
                                      0, -5.0f, dld_g.ptr, dg_g.ptr, nullptr);
            for (int t = 0; t < 16; ++t) {
              LaunchGlm5NextKdaFbGbFast(dfb.ptr, dfa.ptr + size_t(t) * 128, dgb.ptr, dga.ptr + size_t(t) * 128,
                                        dalog.ptr, ddtb.ptr, 1, 128, 128, nh_k, hd_k, 0, -5.0f,
                                        dld_1.ptr + size_t(t) * kw_k, dg_1.ptr + size_t(t) * kw_k, nullptr);
            }
            HIP_CHECK(hipDeviceSynchronize());
            CheckParity("KdaFbGbLds128 T=16 vs ref",
                        std::max(MaxAbsDiff(dld_r.ToHost(), dld_g.ToHost()), MaxAbsDiff(dg_r.ToHost(), dg_g.ToHost())),
                        5.0e-5f);
            const auto ldg = dld_g.ToHost(), ld1 = dld_1.ToHost();
            CheckParity("KdaFbGbLds128 T=1 == T=16 (bits)",
                        std::memcmp(ldg.data(), ld1.data(), ldg.size() * sizeof(float)) == 0 ? 0.0f : 1.0f, 0.0f);

            // (d) mHC S=8 Fast ProjectDot + Register-held SinkhornPreMixNorm + Split PostResUpdate (d=4096).
            const int d_m = 4096, m_m = 4, flat_m = m_m * d_m, T_m = 8;
            const auto hst_m = RandVec(rng, size_t(T_m * flat_m), -0.35f, 0.35f);
            const auto hsub_m = RandVec(rng, size_t(T_m * d_m), -0.35f, 0.35f);
            const auto hfn_m = to_f16(RandVec(rng, size_t(24 * flat_m), -0.1f, 0.1f));
            const std::vector<float> hsc_m = {0.5f, 0.5f, 0.8f};
            const auto hbs_m = RandVec(rng, 24u, -0.5f, 0.5f);
            const auto hnw_m = RandVec(rng, size_t(d_m), 0.8f, 1.2f);
            DevBuf<float> dst_m(hst_m), dsub_m(hsub_m), dsc_m(hsc_m), dbs_m(hbs_m), dnw_m(hnw_m);
            DevBuf<__half> dfn_m(hfn_m);
            DevBuf<float> dpart_r(static_cast<size_t>(2 * T_m * 24)), dir_r(static_cast<size_t>(T_m));
            DevBuf<float> dpart_f(static_cast<size_t>(8 * T_m * 24)), dsq_f(static_cast<size_t>(8 * T_m));
            DevBuf<float> dhpre_r(static_cast<size_t>(T_m * 4)), dhpost_r(static_cast<size_t>(T_m * 4)),
                dhres_r(static_cast<size_t>(T_m * 16)), dsnorm_r(static_cast<size_t>(T_m * d_m));
            DevBuf<float> dhpre_f(static_cast<size_t>(T_m * 4)), dhpost_f(static_cast<size_t>(T_m * 4)),
                dhres_f(static_cast<size_t>(T_m * 16)), dsnorm_f(static_cast<size_t>(T_m * d_m));
            DevBuf<float> dhpre_1(static_cast<size_t>(T_m * 4)), dhpost_1(static_cast<size_t>(T_m * 4)),
                dhres_1(static_cast<size_t>(T_m * 16)), dsnorm_1(static_cast<size_t>(T_m * d_m));
            DevBuf<float> dpost_r(static_cast<size_t>(T_m * flat_m)), dpost_s(static_cast<size_t>(T_m * flat_m));
            hipLaunchKernelGGL(Glm5NextMhcProjectDotF16Kernel, dim3(25u, static_cast<unsigned>((T_m + 3) / 4), 2u),
                               dim3(256), 0, nullptr, dst_m.ptr, dfn_m.ptr, T_m, m_m, d_m, 2, 1e-5f, dpart_r.ptr,
                               dir_r.ptr);
            hipLaunchKernelGGL(Glm5NextMhcSinkhornPreMixNormKernel, dim3(static_cast<unsigned>(T_m)), dim3(256), 0,
                               nullptr, dst_m.ptr, dpart_r.ptr, dir_r.ptr, dsc_m.ptr, dbs_m.ptr, dnw_m.ptr, T_m, m_m,
                               d_m, 2, 20, 1e-6f, 1e-5f, dhpre_r.ptr, dhpost_r.ptr, dhres_r.ptr, dsnorm_r.ptr);
            hipLaunchKernelGGL(Glm5NextMhcProjectDotF16FastKernel<8>, dim3(6u, 8u, 1u), dim3(128), 0, nullptr,
                               dst_m.ptr, dfn_m.ptr, T_m, flat_m, 8, dpart_f.ptr, dsq_f.ptr);
            hipLaunchKernelGGL(Glm5NextMhcSinkhornPreMixNormKernel, dim3(static_cast<unsigned>(T_m)), dim3(256), 0,
                               nullptr, dst_m.ptr, dpart_f.ptr, dir_r.ptr, dsc_m.ptr, dbs_m.ptr, dnw_m.ptr, T_m, m_m,
                               d_m, 8, 20, 1e-6f, 1e-5f, dhpre_f.ptr, dhpost_f.ptr, dhres_f.ptr, dsnorm_f.ptr,
                               dsq_f.ptr);
            for (int t = 0; t < T_m; ++t) {
              hipLaunchKernelGGL(Glm5NextMhcProjectDotF16FastKernel<1>, dim3(6u, 8u, 1u), dim3(128), 0, nullptr,
                                 dst_m.ptr + size_t(t) * flat_m, dfn_m.ptr, 1, flat_m, 8, dpart_f.ptr, dsq_f.ptr);
              hipLaunchKernelGGL(Glm5NextMhcSinkhornPreMixNormKernel, dim3(1u), dim3(256), 0, nullptr,
                                 dst_m.ptr + size_t(t) * flat_m, dpart_f.ptr, dir_r.ptr, dsc_m.ptr, dbs_m.ptr,
                                 dnw_m.ptr, 1, m_m, d_m, 8, 20, 1e-6f, 1e-5f, dhpre_1.ptr + size_t(t) * 4,
                                 dhpost_1.ptr + size_t(t) * 4, dhres_1.ptr + size_t(t) * 16,
                                 dsnorm_1.ptr + size_t(t) * d_m, dsq_f.ptr);
            }
            hipLaunchKernelGGL(Glm5NextMhcPostResUpdateFusedKernel, dim3(static_cast<unsigned>(T_m)), dim3(256), 0,
                               nullptr, dst_m.ptr, dsub_m.ptr, dhres_f.ptr, dhpost_f.ptr, T_m, d_m, dpost_r.ptr);
            hipLaunchKernelGGL(Glm5NextMhcPostResUpdateFusedSplitKernel,
                               dim3(static_cast<unsigned>(((d_m >> 2) + 127) / 128), static_cast<unsigned>(T_m)),
                               dim3(128), 0, nullptr, dst_m.ptr, dsub_m.ptr, dhres_f.ptr, dhpost_f.ptr, T_m, d_m,
                               dpost_s.ptr);
            HIP_CHECK(hipDeviceSynchronize());
            CheckParity("mHC ProjectDotFast S=8 vs ref", MaxAbsDiff(dsnorm_r.ToHost(), dsnorm_f.ToHost()), 5.0e-5f);
            const auto sn_f = dsnorm_f.ToHost(), sn_1 = dsnorm_1.ToHost();
            CheckParity("mHC ProjectDotFast T=1 == T=8 (bits)",
                        std::memcmp(sn_f.data(), sn_1.data(), sn_f.size() * sizeof(float)) == 0 ? 0.0f : 1.0f, 0.0f);
            const auto pr_r = dpost_r.ToHost(), pr_s = dpost_s.ToHost();
            CheckParity("mHC PostResUpdateSplit == Fused (bits)",
                        std::memcmp(pr_r.data(), pr_s.data(), pr_r.size() * sizeof(float)) == 0 ? 0.0f : 1.0f, 0.0f);

            auto f32_to_bf16_v = [](float f) -> uint16_t {
              uint32_t u = 0;
              std::memcpy(&u, &f, 4);
              return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            };
            // (e) Dev-pos 8-warp Glm5NextDsaScoreBlocksBatchBf16Kernel == Glm5NextDsaScoreBlocksBf16Kernel (0-ULP!).
            const int n_blk_s = 700, qb_s = 4, ih_s = 32, id_s = 128;
            const auto hqi_s = RandVec(rng, size_t(qb_s * ih_s * id_s), -0.3f, 0.3f);
            const auto hwi_s = RandVec(rng, size_t(qb_s * ih_s), 0.1f, 0.8f);
            std::vector<uint16_t> hkp_s(size_t(n_blk_s * id_s));
            for (size_t i = 0; i < hkp_s.size(); ++i) hkp_s[i] = f32_to_bf16_v(RandVec(rng, 1u, -0.3f, 0.3f)[0]);
            const std::vector<int> hpos_s = {n_blk_s * 4 - qb_s};
            DevBuf<float> dqi_s(hqi_s), dwi_s(hwi_s), dsc_ref(size_t(qb_s * n_blk_s)), dsc_dev(size_t(qb_s * n_blk_s));
            DevBuf<uint16_t> dkp_s(hkp_s);
            DevBuf<int> dpos_s(hpos_s);
            for (int q = 0; q < qb_s; ++q) {
              const int nb_q = (hpos_s[0] + q + 1 + 3) / 4;
              hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(static_cast<unsigned>(nb_q)), dim3(256), 0,
                                 nullptr, dqi_s.ptr + size_t(q) * ih_s * id_s, dwi_s.ptr + size_t(q) * ih_s, dkp_s.ptr,
                                 nullptr, -1, nb_q, ih_s, id_s, dsc_ref.ptr + size_t(q) * n_blk_s);
            }
            hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchBf16Kernel, dim3(80u), dim3(256), 0, nullptr, dqi_s.ptr,
                               dwi_s.ptr, dkp_s.ptr, qb_s, 0, 4, 0, size_t(n_blk_s), ih_s, id_s, dsc_dev.ptr,
                               dpos_s.ptr);
            HIP_CHECK(hipDeviceSynchronize());
            const auto sref = dsc_ref.ToHost(), sdev = dsc_dev.ToHost();
            int score_bit_diff = 0;
            for (int q = 0; q < qb_s; ++q) {
              const int nb_q = (hpos_s[0] + q + 1 + 3) / 4;
              if (std::memcmp(sref.data() + size_t(q) * n_blk_s, sdev.data() + size_t(q) * n_blk_s,
                              size_t(nb_q) * sizeof(float)) != 0) {
                ++score_bit_diff;
              }
            }
            CheckParity("DSA ScoreBlocksBatch dev-pos == ref (bits)", float(score_bit_diff), 0.0f);

            // (f) Shared-KV Split-K 64-Head BF16 WMMA Sparse MLA decode (T=1, 4, 8; dense 600 & sparse 2048/3000)
            //     vs Glm5NextMlaAbsorbedDecodeFastKernel!
            {
              Glm5NextConfig mlacfg;
              mlacfg.geom = kGlm5NextTiny;
              mlacfg.geom.hidden_size = 512;
              mlacfg.geom.intermediate_size = 512;
              mlacfg.geom.moe_intermediate_size = 512;
              mlacfg.geom.num_attention_heads = 64;
              mlacfg.geom.num_key_value_heads = 64;
              mlacfg.geom.kv_lora_rank = 512;
              mlacfg.geom.qk_head_dim = 256;
              mlacfg.geom.qk_nope_head_dim = 256;
              mlacfg.geom.qk_rope_head_dim = 0;
              mlacfg.geom.v_head_dim = 256;
              mlacfg.geom.num_hidden_layers = 2;
              mlacfg.geom.first_k_dense_replace = 2;
              mlacfg.geom.num_nextn_predict_layers = 0;
              mlacfg.geom.max_position_embeddings = 3072;
              mlacfg.layer_types = mlacfg.geom.DefaultLayerTypes();
              mlacfg.mlp_layer_types = mlacfg.geom.DefaultMlpTypes();
              Glm5NextDeviceWorkspace ws_mla(mlacfg, 64, 3072, 32, 8);

              const int L_kv = 2600, nh_m = 64, Dq_m = 256, Dv_m = 256, R_m = 512;
              const auto hckv = RandVec(rng, size_t(L_kv * R_m), -0.6f, 0.6f);
              const auto hq_m = RandVec(rng, size_t(8 * nh_m * Dq_m), -0.25f, 0.25f);
              const auto hwuk = to_f16(RandVec(rng, size_t(nh_m * Dq_m * R_m), -0.06f, 0.06f));
              const auto hwuv = to_f16(RandVec(rng, size_t(nh_m * Dv_m * R_m), -0.06f, 0.06f));
              DevBuf<float> dckv(hckv), dsc_kv(static_cast<size_t>(L_kv)), dq_m(hq_m);
              DevBuf<uint8_t> dfp8(size_t(L_kv * R_m));
              DevBuf<__half> dwuk(hwuk), dwuv(hwuv);
              hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(static_cast<unsigned>(L_kv)), dim3(256), 0, nullptr,
                                 dckv.ptr, L_kv, R_m, dfp8.ptr, dsc_kv.ptr);

              std::vector<int> hsel(2048);
              for (int i = 0; i < 2048; ++i) hsel[size_t(i)] = (i * 5) % L_kv;
              std::sort(hsel.begin(), hsel.end());
              const std::vector<int> hnsel = {2048};
              DevBuf<int> dsel(hsel), dnsel(hnsel);
              DevBuf<float> dout_ref(size_t(8 * nh_m * Dv_m)), dout_sk(size_t(8 * nh_m * Dv_m));
              for (int Tm : {1, 4, 8}) {
                Glm5NextMlaDecodeBatchArgs margs{};
                for (int i = 0; i < Tm; ++i) {
                  margs.kv_fp8[i] = dfp8.ptr;
                  margs.kv_scale[i] = dsc_kv.ptr;
                  margs.sel[i] = (i & 1) ? nullptr : dsel.ptr;
                  margs.n_sel_dev[i] = (i & 1) ? nullptr : dnsel.ptr;
                  margs.fixed_n_sel[i] = (i & 1) ? 600 : 0;
                }
                detail::LaunchMlaFastDispatch(dq_m.ptr, dwuk.ptr, dwuv.ptr, margs, Tm, nh_m, Dq_m, Dv_m,
                                              ws_mla.mla_q_abs, dout_ref.ptr, nullptr);
                const bool ran_sk = detail::LaunchMlaSplitKSparseWmma(dq_m.ptr, dwuk.ptr, dwuv.ptr, margs, Tm, nh_m,
                                                                      Dq_m, Dv_m, ws_mla, dout_sk.ptr, nullptr);
                HIP_CHECK(hipDeviceSynchronize());
                if (!crucible::NumericsExact() && !ran_sk) {
                  std::fprintf(stderr, "FAIL: LaunchMlaSplitKSparseWmma did not dispatch\n");
                  std::exit(1);
                }
                if (ran_sk) {
                  auto r = dout_ref.ToHost(), g = dout_sk.ToHost();
                  r.resize(size_t(Tm * nh_m * Dv_m));
                  g.resize(size_t(Tm * nh_m * Dv_m));
                  char lbl[96];
                  std::snprintf(lbl, sizeof(lbl), "MlaSplitKSparseWmma T=%d vs AbsorbedFast", Tm);
                  CheckParity(lbl, MaxAbsDiff(r, g), 3.5e-2f);
                }
              }
            }

            // (g) KDA S_after_0 + replay rollback (hd=128, k=15 -> T=16): 0-ULP bit-exact for step_idx={1,3,7,14}!
            {
              const int T_rp = 16, nh_rp = 4, hd_rp = 128, kw_rp = nh_rp * hd_rp;
              const float sc_rp = 1.0f / std::sqrt(float(hd_rp));
              const auto hq_r = RandVec(rng, size_t(T_rp * kw_rp), -0.2f, 0.2f);
              const auto hk_r = RandVec(rng, size_t(T_rp * kw_rp), -0.2f, 0.2f);
              const auto hv_r = RandVec(rng, size_t(T_rp * kw_rp), -0.2f, 0.2f);
              const auto hld_r = RandVec(rng, size_t(T_rp * kw_rp), -2.5f, -0.05f);
              const auto hb_r = RandVec(rng, size_t(T_rp * nh_rp), 0.05f, 0.4f);
              const std::vector<uint16_t> hs_init(size_t(nh_rp * hd_rp * hd_rp), f32_to_bf16_v(0.03f));

              const size_t vec_stride = Align256(size_t(kw_rp) * sizeof(float));
              const size_t beta_stride = Align256(size_t(nh_rp) * sizeof(float));
              const size_t step_stride = 3u * vec_stride + beta_stride;
              DevBuf<float> dq_r(hq_r), dk_r(hk_r), dv_r(hv_r), dld_r2(hld_r), db_r(hb_r),
                  dout_r2(size_t(T_rp * kw_rp));
              DevBuf<uint16_t> ds_ver(hs_init), ds_snap0(hs_init.size()), ds_dst(hs_init.size());
              DevBuf<uint8_t> dreplay(size_t(T_rp - 2) * step_stride);
              hipLaunchKernelGGL(Glm5NextKdaDecodeSplitHalfBf16Kernel, dim3(static_cast<unsigned>(2 * nh_rp)), dim3(64),
                                 0, nullptr, dq_r.ptr, dk_r.ptr, dv_r.ptr, dld_r2.ptr, db_r.ptr, T_rp, nh_rp, sc_rp,
                                 ds_ver.ptr, dout_r2.ptr, ds_snap0.ptr, dreplay.ptr, step_stride, vec_stride);
              HIP_CHECK(hipDeviceSynchronize());

              for (int step_idx : {1, 3, 7, 14}) {
                DevBuf<uint16_t> ds_ar(hs_init);
                hipLaunchKernelGGL(Glm5NextKdaDecodeSplitHalfBf16Kernel, dim3(static_cast<unsigned>(2 * nh_rp)),
                                   dim3(64), 0, nullptr, dq_r.ptr, dk_r.ptr, dv_r.ptr, dld_r2.ptr, db_r.ptr,
                                   step_idx + 1, nh_rp, sc_rp, ds_ar.ptr, dout_r2.ptr);
                Glm5NextKdaReplayArgs rargs{};
                rargs.n_layers = 1;
                rargs.dst_state[0] = ds_dst.ptr;
                rargs.src_state0[0] = ds_snap0.ptr;
                rargs.replay_base[0] = dreplay.ptr;
                hipLaunchKernelGGL(Glm5NextRestoreKdaStateReplaySplitHalfKernel,
                                   dim3(static_cast<unsigned>(2 * nh_rp), 1u), dim3(64), 0, nullptr, rargs, step_idx,
                                   nh_rp, step_stride, vec_stride);
                HIP_CHECK(hipDeviceSynchronize());
                const auto har = ds_ar.ToHost(), hrp = ds_dst.ToHost();
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "KDA Replay SplitHalf step=%d == AR (bits)", step_idx);
                CheckParity(lbl, std::memcmp(har.data(), hrp.data(), har.size() * sizeof(uint16_t)) == 0 ? 0.0f : 1.0f,
                            0.0f);
              }
            }
          }
        }
      }
    }
  }

  // 0-ULP parity for persistent DSA decode, register-cached verify, bank-cliff-free score pitch,
  // 16 KiB XOR-swizzled WMMA DSA scorer, and exact sampled-threshold decode filter.
  {
    std::mt19937 rng_dsa(20261230);
    constexpr int kIdxH = 32, kIdxD = 128, kKpool = 4, kTopK = 2048;
    constexpr int kMaxB = 36864;  // 144K tokens (> kDsaFilterMaxSurvivors=32768 to exercise overflow fallback)
    const auto hq = RandVec(rng_dsa, size_t(16) * kIdxH * kIdxD, -0.4f, 0.4f);
    const auto hw = RandVec(rng_dsa, size_t(16) * kIdxH, -0.5f, 0.5f);
    const auto hk_f = RandVec(rng_dsa, size_t(kMaxB) * kIdxD, -0.4f, 0.4f);
    std::vector<uint16_t> hk_bf16(hk_f.size());
    auto f32_to_bf16_u = [](float x) -> uint16_t {
      uint32_t u = 0;
      std::memcpy(&u, &x, 4);
      const uint32_t lsb = (u >> 16) & 1u;
      return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
    };
    for (size_t i = 0; i < hk_f.size(); ++i) hk_bf16[i] = f32_to_bf16_u(hk_f[i]);

    DevBuf<float> dq(hq), dw(hw);
    DevBuf<uint16_t> dk(hk_bf16);

    // (1) Glm5NextDsaScoreBlocksBatchRegBf16Kernel<1,4,8> vs baseline Glm5NextDsaScoreBlocksBatchBf16Kernel (0-ULP).
    for (int qb : {1, 3, 4, 7, 8}) {
      const int pos0 = 4096;
      const int nb = (pos0 + qb + kKpool - 1) / kKpool;
      const size_t pitch = DsaScorePitch(static_cast<size_t>(nb));
      DevBuf<float> dref(size_t(qb) * pitch), dnew(size_t(qb) * pitch);
      HIP_CHECK(hipMemset(dref.ptr, 0, size_t(qb) * pitch * sizeof(float)));
      HIP_CHECK(hipMemset(dnew.ptr, 0, size_t(qb) * pitch * sizeof(float)));
      hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchBf16Kernel, dim3(static_cast<unsigned>(nb)), dim3(256), 0, nullptr,
                         dq.ptr, dw.ptr, dk.ptr, qb, pos0, kKpool, nb, pitch, kIdxH, kIdxD, dref.ptr);
      detail::LaunchDsaScoreBatchPersistent(dq.ptr, dw.ptr, dk.ptr, qb, pos0, kKpool, nb, pitch, kIdxH, kIdxD, dnew.ptr,
                                            nullptr, nullptr, nullptr, 0, nullptr);
      HIP_CHECK(hipDeviceSynchronize());
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "DSA BatchReg qb=%d vs BatchBf16 (0-ULP)", qb);
      CheckPrefillBits(lbl, dref, dnew);
    }

    // (2) 16 KiB XOR-swizzled Glm5NextDsaScoreBlocksWmmaBf16BatchedKernel<8> vs BatchBf16!
    {
      const int qb = 13, pos0 = 1024;
      const int nb = (pos0 + qb + kKpool - 1) / kKpool;
      const size_t pitch = DsaScorePitch(static_cast<size_t>(nb));
      DevBuf<float> dref(size_t(qb) * pitch), dwmma(size_t(qb) * pitch);
      HIP_CHECK(hipMemset(dref.ptr, 0, size_t(qb) * pitch * sizeof(float)));
      HIP_CHECK(hipMemset(dwmma.ptr, 0, size_t(qb) * pitch * sizeof(float)));
      hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchBf16Kernel, dim3(80u), dim3(256), 0, nullptr,
                         dq.ptr, dw.ptr, dk.ptr, qb, pos0, kKpool, nb, pitch, kIdxH, kIdxD, dref.ptr);
      hipLaunchKernelGGL((Glm5NextDsaScoreBlocksWmmaBf16BatchedKernel<8>),
                         dim3(static_cast<unsigned>((nb + 63) / 64), static_cast<unsigned>((qb + 7) / 8)), dim3(256), 0,
                         nullptr, dq.ptr, dw.ptr, dk.ptr, qb, pos0, kKpool, nb, pitch, dwmma.ptr);
      HIP_CHECK(hipDeviceSynchronize());
      auto hr = dref.ToHost(), hw_o = dwmma.ToHost();
      float max_e = 0.0f;
      for (int q = 0; q < qb; ++q) {
        const int nb_q = (pos0 + q + 1 + kKpool - 1) / kKpool;
        for (int b = 0; b < nb_q; ++b) {
          max_e = std::max(max_e, std::fabs(hr[size_t(q) * pitch + b] - hw_o[size_t(q) * pitch + b]));
        }
      }
      CheckParity("DSA WMMA vs F32 ref", max_e, 1.5e-2f);
    }

    // (3) Exact sampled-threshold decode filter (normal + overflow + pos0_dev) == dense radix (0-ULP)!
    {
      Glm5NextConfig dcfg{};
      dcfg.geom = kGlm5NextTiny;
      dcfg.geom.index_n_heads = kIdxH;
      dcfg.geom.index_head_dim = kIdxD;
      dcfg.geom.index_kpool = kKpool;
      dcfg.geom.index_topk = kTopK;
      dcfg.geom.max_position_embeddings = kMaxB * kKpool;
      dcfg.layer_types = dcfg.geom.DefaultLayerTypes();
      dcfg.mlp_layer_types = dcfg.geom.DefaultMlpTypes();
      Glm5NextDeviceWorkspace ws_dsa(dcfg, 16, kMaxB * kKpool, 32, 1);

      const int seq_len = kMaxB * kKpool - 1;  // has partial tail = 3!
      const int n_complete = seq_len / kKpool;
      const int tail = seq_len % kKpool;
      const int k_blocks = kTopK / kKpool;
      DevBuf<int> dsel_ref(kTopK + kKpool), dsel_new(kTopK + kKpool), dnsel_ref(1), dnsel_new(1);
      const std::vector<int> hpos = {seq_len - 1};
      DevBuf<int> dpos(hpos);

      auto check_sampled = [&](const char* tag, bool use_pos_dev, bool expect_ovf) {
        hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(80u), dim3(256), 0, nullptr,
                           dq.ptr, dw.ptr, dk.ptr, nullptr, -1, n_complete, kIdxH, kIdxD, ws_dsa.dsa_block_scores);
        LaunchGlm5NextDsaTopKSelectImpl(ws_dsa.dsa_block_scores, seq_len, kKpool, kTopK, true, ws_dsa.dsa_radix,
                                        dsel_ref.ptr, dnsel_ref.ptr, nullptr);
        detail::LaunchDsaSampledDecodeRow(dq.ptr, dw.ptr, dk.ptr, nullptr, nullptr, 0, n_complete, kKpool, k_blocks,
                                          tail, true, ws_dsa, dsel_new.ptr, dnsel_new.ptr,
                                          use_pos_dev ? dpos.ptr : nullptr, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        Glm5NextDsaRadixScratch hscr{};
        HIP_CHECK(hipMemcpy(&hscr, ws_dsa.dsa_radix, sizeof(hscr), hipMemcpyDeviceToHost));
        if ((hscr.sample_overflow != 0) != expect_ovf) {
          std::fprintf(stderr, "FAIL %s: sample_overflow=%d expected=%d\n", tag, hscr.sample_overflow, expect_ovf ? 1 : 0);
          std::exit(1);
        }
        CheckPrefillBits(tag, dnsel_ref, dnsel_new);
        const int n_sel = dnsel_ref.ToHost()[0];
        auto a = dsel_ref.ToHost(), b = dsel_new.ToHost();
        CheckParity(tag, std::memcmp(a.data(), b.data(), size_t(n_sel) * sizeof(int)) == 0 ? 0.0f : 1.0f, 0.0f);
      };

      check_sampled("DSA SampledFilter normal (host len)", false, false);
      check_sampled("DSA SampledFilter normal (pos0_dev)", true, false);

      // Force multi-flush (>64 survivors/block across 80 blocks, below 16384 overflow) for batched LDS survivor buffering.
      {
        std::vector<uint16_t> hk_hi(hk_bf16);
        for (int b = 0; b < kMaxB; ++b) {
          // Make ~10000 blocks high-scoring so each of 80 blocks flushes > 1 full 64-entry LDS buffer + partial tail.
          if ((b % 3) != 0) continue;
          for (int d = 0; d < kIdxD; ++d) hk_hi[size_t(b) * kIdxD + d] = f32_to_bf16_u(0.5f + 0.0001f * float(b & 63));
        }
        HIP_CHECK(hipMemcpy(dk.ptr, hk_hi.data(), hk_hi.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        check_sampled("SampledFilter LDS batch multi-flush (>64/block)", true, false);
        HIP_CHECK(hipMemcpy(dk.ptr, hk_bf16.data(), hk_bf16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
      }

      // Force overflow via constant keys (every block ties at threshold -> gated fallback executes!).
      std::vector<uint16_t> hk_const(hk_bf16.size(), f32_to_bf16_u(0.25f));
      HIP_CHECK(hipMemcpy(dk.ptr, hk_const.data(), hk_const.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
      check_sampled("DSA SampledFilter overflow fallback", true, true);
      HIP_CHECK(hipMemcpy(dk.ptr, hk_bf16.data(), hk_bf16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    }

    auto fill_rand_f = [](std::vector<float>& v, uint32_t seed, float scale = 1.0f) {
      std::mt19937 g(seed);
      std::uniform_real_distribution<float> dist(-scale, scale);
      for (float& x : v) x = dist(g);
    };

    // (4) Per-route MoE down_out combine == Glm5NextMoeDownOutCombineKernel (0-ULP)!
    {
      constexpr int H = 4096, K = 8, E = 16;
      std::vector<float> hsvh_f(size_t(E) * H);
      fill_rand_f(hsvh_f, 8800u, 0.7f);
      std::vector<__half> hsvh(hsvh_f.size());
      for (size_t i = 0; i < hsvh.size(); ++i) hsvh[i] = __float2half(hsvh_f[i]);
      DevBuf<__half> dsvh(hsvh);
      std::vector<Glm5NextDeviceExpert> hexp(E);
      for (int e = 0; e < E; ++e) hexp[size_t(e)].down.svh = dsvh.ptr + size_t(e) * H;
      DevBuf<Glm5NextDeviceExpert> dexp(hexp);
      for (int tc : {1, 4, 8}) {
        for (int S : {1, 4}) {
          std::vector<int> hids(size_t(tc) * K);
          std::vector<float> hwt(size_t(tc) * K);
          std::vector<float> hpart(size_t(tc) * K * size_t(S) * H);
          std::vector<float> hsh(size_t(tc) * H);
          for (int i = 0; i < tc * K; ++i) hids[size_t(i)] = (i * 5 + tc) % E;
          fill_rand_f(hwt, 8900u + uint32_t(tc * 17 + S), 0.2f);
          fill_rand_f(hpart, 8901u + uint32_t(tc * 17 + S), 0.3f);
          fill_rand_f(hsh, 8902u + uint32_t(tc * 17 + S), 0.5f);
          DevBuf<int> dids(hids);
          DevBuf<float> dwt(hwt), dpart(hpart), dsh(hsh), dref(size_t(tc) * H), dnew(size_t(tc) * H);
          const int out_w = tc * (H / 128);
          hipLaunchKernelGGL(Glm5NextMoeDownOutCombineKernel, dim3(unsigned((out_w + 7) / 8)), dim3(256), 0, nullptr,
                             dexp.ptr, dids.ptr, dwt.ptr, dpart.ptr, dsh.ptr, tc, K, H, dref.ptr, S);
          hipLaunchKernelGGL(Glm5NextMoeDownOutCombinePerRouteKernel, dim3(unsigned(out_w)), dim3(256), 0, nullptr,
                             dexp.ptr, dids.ptr, dwt.ptr, dpart.ptr, dsh.ptr, tc, H, dnew.ptr, S);
          HIP_CHECK(hipDeviceSynchronize());
          CheckPrefillBits("MoeDownOutCombinePerRoute 0-ULP", dref, dnew);
        }
      }
    }
  }

  std::printf("test_glm5next_gpu_parity: ALL PASS\n");
  return 0;
}
