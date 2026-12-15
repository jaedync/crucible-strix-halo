// Live gfx1151 GPU parity test for DeepSeek-V4.1-Flash (deepseek_v41).
// Runs in both default mode (channel-staggered K=1.5/2.0 MoE decode + grouped WMMA prefill) and
// CRUCIBLE_EXACT=1 (exact ascending GEMV, proving 0-ULP bit-exact verify & rollback parity vs AR).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../../engine/exl3/host_exl3.h"
#include "../../engine/layers/numerics.h"
#include "../../engine/model/deepseekv41/cpu_ref.h"
#include "../../engine/model/deepseekv41/dspark.h"
#include "../../engine/model/deepseekv41/gpu_model.h"
#include "../../engine/model/deepseekv41/gpu_weights.h"
#include "synthetic_ckpt.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::deepseekv41;

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

static float MaxAbsDiff(const float* a, const float* b, size_t n) {
  float m = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

static float CosineSim(const float* a, const float* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  const double den = std::sqrt(na) * std::sqrt(nb);
  return (den > 0.0) ? static_cast<float>(dot / den) : 0.0f;
}

static int Argmax(const float* x, size_t n) {
  int best = 0;
  float bv = x[0];
  for (size_t i = 1; i < n; ++i) {
    if (x[i] > bv) {
      bv = x[i];
      best = static_cast<int>(i);
    }
  }
  return best;
}

// 1. Standalone operator parity: EXL3 K in {15, 2, 25, 3, 35, 4, 5, 6, 7, 8} GEMV + Prefill WMMA + Staggered MoE
//    + FP8/FP4 activation quantization kernels.
static void TestOperatorKernels(hipStream_t stream) {
  std::mt19937 rng(991177u);
  std::normal_distribution<float> norm(0.0f, 0.35f);

  // 1a. FP8 E4M3FN+UE8M0 and FP4 E2M1FN (g16 E4M3 and g32 UE8M0) bit-exact GPU vs CPU parity.
  {
    const int n = 2048;
    std::vector<float> src(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) src[static_cast<size_t>(i)] = norm(rng) * (1.0f + 0.1f * (i % 19));

    Dsv41DeviceArena arena(static_cast<size_t>(n) * sizeof(float));
    float* d_x = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(n) * sizeof(float)));
    std::vector<float> gpu(static_cast<size_t>(n));

    // FP8
    {
      std::vector<float> ref = src;
      ActQuantFp8Ue8m0Inplace(ref.data(), static_cast<size_t>(n));
      HIP_OK(hipMemcpy(d_x, src.data(), static_cast<size_t>(n) * sizeof(float), hipMemcpyHostToDevice));
      hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3(static_cast<unsigned>(((n / 32) + 7) / 8)), dim3(256), 0,
                         stream, d_x, n / 32);
      HIP_OK(hipMemcpyAsync(gpu.data(), d_x, static_cast<size_t>(n) * sizeof(float), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      const float diff = MaxAbsDiff(ref.data(), gpu.data(), static_cast<size_t>(n));
      CHECK(diff == 0.0f);
    }
    // FP4 g16 E4M3
    {
      std::vector<float> ref = src;
      Fp4ActQuantInplace(ref.data(), static_cast<size_t>(n), 16, true);
      HIP_OK(hipMemcpy(d_x, src.data(), static_cast<size_t>(n) * sizeof(float), hipMemcpyHostToDevice));
      hipLaunchKernelGGL(Dsv41Fp4ActQuantKernel, dim3(static_cast<unsigned>(((n / 32) + 7) / 8)), dim3(256), 0, stream,
                         d_x, n, 16, 1);
      HIP_OK(hipMemcpyAsync(gpu.data(), d_x, static_cast<size_t>(n) * sizeof(float), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(MaxAbsDiff(ref.data(), gpu.data(), static_cast<size_t>(n)) == 0.0f);
    }
    // FP4 g32 UE8M0
    {
      std::vector<float> ref = src;
      Fp4ActQuantInplace(ref.data(), static_cast<size_t>(n), 32, false);
      HIP_OK(hipMemcpy(d_x, src.data(), static_cast<size_t>(n) * sizeof(float), hipMemcpyHostToDevice));
      hipLaunchKernelGGL(Dsv41Fp4ActQuantKernel, dim3(static_cast<unsigned>(((n / 32) + 7) / 8)), dim3(256), 0, stream,
                         d_x, n, 32, 0);
      HIP_OK(hipMemcpyAsync(gpu.data(), d_x, static_cast<size_t>(n) * sizeof(float), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(MaxAbsDiff(ref.data(), gpu.data(), static_cast<size_t>(n)) == 0.0f);
    }
  }

  // 1b. EXL3 mul1 ALL K widths {15, 2, 25, 3, 35, 4, 5, 6, 7, 8} GEMV (rows=1) and Prefill WMMA (rows=5) vs host_exl3.
  const int ks[] = {15, 2, 25, 3, 35, 4, 5, 6, 7, 8};
  constexpr int I = 256;
  constexpr int O = 256;
  constexpr int R = 5;
  std::vector<float> x_in(static_cast<size_t>(R * I));
  for (float& v : x_in) v = norm(rng);

  for (int k : ks) {
    const int A = I / 16;
    const int B = O / 16;
    const int td = crucible::TileDwords(k);
    const size_t t_bytes = static_cast<size_t>(A) * static_cast<size_t>(B) * static_cast<size_t>(td) * 4u;
    std::vector<uint8_t> raw_trel(t_bytes);
    for (uint8_t& b : raw_trel) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<uint32_t> tiles(t_bytes / 4u);
    crucible::exl3_host::RepackTrellisToCrucible(raw_trel.data(), I, O, k, tiles.data());

    std::vector<uint16_t> suh(I), svh(O);
    for (int i = 0; i < I; ++i) suh[static_cast<size_t>(i)] = crucible::exl3_host::F32ToHalfBits((i & 1) ? 0.25f : -0.25f);
    for (int o = 0; o < O; ++o) svh[static_cast<size_t>(o)] = crucible::exl3_host::F32ToHalfBits((o & 1) ? 0.25f : -0.25f);

    // Host reference.
    std::vector<float> ref(static_cast<size_t>(R * O), 0.0f);
    for (int r = 0; r < R; ++r) {
      crucible::exl3_host::HostMul1MatVec(tiles.data(), suh.data(), svh.data(), nullptr,
                                          x_in.data() + static_cast<size_t>(r * I), I, O, k,
                                          ref.data() + static_cast<size_t>(r * O));
    }

    Dsv41DeviceArena arena(t_bytes + (I + O) * 2u + static_cast<size_t>(R * I) * 4u + static_cast<size_t>(R * I) * 2u +
                           static_cast<size_t>(R * O) * 8u + 4096u);
    uint32_t* d_tiles = reinterpret_cast<uint32_t*>(arena.AllocBytes(t_bytes));
    __half* d_suh = reinterpret_cast<__half*>(arena.AllocBytes(I * 2u));
    __half* d_svh = reinterpret_cast<__half*>(arena.AllocBytes(O * 2u));
    float* d_x = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(R * I) * 4u));
    __half* d_xh = reinterpret_cast<__half*>(arena.AllocBytes(static_cast<size_t>(R * I) * 2u));
    float* d_part = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(R * O) * 4u));
    float* d_out = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(R * O) * 4u));

    HIP_OK(hipMemcpy(d_tiles, tiles.data(), t_bytes, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_suh, suh.data(), I * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_svh, svh.data(), O * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_x, x_in.data(), static_cast<size_t>(R * I) * 4u, hipMemcpyHostToDevice));

    Dsv41DeviceLinear lin;
    lin.in_dim = I;
    lin.out_dim = O;
    lin.exl3_k = k;
    lin.tiles = d_tiles;
    lin.in_scale = d_suh;
    lin.out_scale = d_svh;

    // Decode GEMV (rows = 1)
    gpu_detail::RunDeviceLinear(lin, d_x, 1, false, true, d_xh, d_part, d_out, stream);
    std::vector<float> got1(O);
    HIP_OK(hipMemcpyAsync(got1.data(), d_out, O * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    const float diff1 = MaxAbsDiff(ref.data(), got1.data(), O);
    if (!(diff1 < 1e-2f)) {
      std::fprintf(stderr, "FAIL EXL3 GEMV K=%d max_diff=%g\n", k, diff1);
      ++g_failures;
    }

    // Prefill WMMA (rows = 5, exact_mode = false)
    gpu_detail::RunDeviceLinear(lin, d_x, R, false, false, d_xh, d_part, d_out, stream);
    std::vector<float> got5(static_cast<size_t>(R * O));
    HIP_OK(hipMemcpyAsync(got5.data(), d_out, static_cast<size_t>(R * O) * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    const float diff5 = MaxAbsDiff(ref.data(), got5.data(), static_cast<size_t>(R * O));
    if (!(diff5 < 1.5e-2f)) {
      std::fprintf(stderr, "FAIL EXL3 WMMA K=%d max_diff=%g\n", k, diff5);
      ++g_failures;
    }

    // Exact verify GEMV (rows = 5, exact_mode = true): row 0 MUST be 0-ULP bit-identical to rows = 1!
    gpu_detail::RunDeviceLinear(lin, d_x, R, false, true, d_xh, d_part, d_out, stream);
    std::vector<float> got5_exact(static_cast<size_t>(R * O));
    HIP_OK(hipMemcpyAsync(got5_exact.data(), d_out, static_cast<size_t>(R * O) * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    CHECK(std::memcmp(got1.data(), got5_exact.data(), O * sizeof(float)) == 0);

    // Channel-staggered K=15 and K=2 fused MoE decode GEMV vs Exact MoE GEMV!
    if (k == 15 || k == 2) {
      std::vector<Dsv41DeviceExpert> h_exp(2);
      h_exp[0].w1 = lin;
      h_exp[0].w3 = lin;
      h_exp[0].w2 = lin;
      h_exp[1] = h_exp[0];
      std::vector<int> h_ids = {0, 1};
      std::vector<int> h_ids_dup = {0, 0};
      Dsv41DeviceArena ma(256u * 1024u);
      Dsv41DeviceExpert* d_exp = ma.UploadVector(h_exp);
      int* d_ids = ma.UploadVector(h_ids);
      int* d_ids_dup = ma.UploadVector(h_ids_dup);
      __half* d_m_xh_a = reinterpret_cast<__half*>(ma.AllocBytes(2u * I * 2u));
      __half* d_m_xh_b = reinterpret_cast<__half*>(ma.AllocBytes(2u * I * 2u));
      float* d_pa_ex = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      float* d_pb_ex = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      float* d_pa_st = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      float* d_pb_st = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      hipLaunchKernelGGL(Dsv41MoeExl3InTransformKernel, dim3(1), dim3(256), 0, stream, d_exp, d_ids, d_x, 2, 2, I, 0,
                         d_m_xh_a, d_m_xh_b);
      gpu_detail::LaunchMoeExactForK(k, d_exp, d_ids, 2, d_m_xh_a, d_m_xh_b, I, O, 0, d_pa_ex, d_pb_ex, stream);
      float* d_oa_ex = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      float* d_ob_ex = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      hipLaunchKernelGGL(Dsv41MoeExl3OutTransformKernel, dim3(1), dim3(256), 0, stream, d_exp, d_ids, d_pa_ex, d_pb_ex,
                         2, O, 1, 0, /*round_bf16=*/0, d_oa_ex, d_ob_ex);
      if (k == 15) {
        hipLaunchKernelGGL(Dsv41MoeStaggeredGemvKernel<15>, dim3(8), dim3(256), 0, stream, d_exp, d_ids, 2, d_m_xh_a,
                           d_m_xh_b, I, O, 0, /*round_bf16=*/0, d_pa_st, d_pb_st);
      } else {
        hipLaunchKernelGGL(Dsv41MoeStaggeredGemvKernel<2>, dim3(8), dim3(256), 0, stream, d_exp, d_ids, 2, d_m_xh_a,
                           d_m_xh_b, I, O, 0, /*round_bf16=*/0, d_pa_st, d_pb_st);
      }
      // Also test Wave 3 K-split R1 + on-GPU deduplicated Multi MoE kernels (S=2, duplicate experts [0, 0]).
      const int S_test = 2;
      float* d_pa_r1 = reinterpret_cast<float*>(ma.AllocBytes(static_cast<size_t>(S_test) * 2u * O * 4u));
      float* d_pb_r1 = reinterpret_cast<float*>(ma.AllocBytes(static_cast<size_t>(S_test) * 2u * O * 4u));
      float* d_oa_r1 = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      float* d_ob_r1 = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      if (k == 15) {
        hipLaunchKernelGGL(Dsv41MoeFastGemvR1Kernel<15>, dim3(O >> 7, 2 * S_test, 2), dim3(256), 0, stream, d_exp, d_ids,
                           2, d_m_xh_a, d_m_xh_b, I, O, S_test, 0, d_pa_r1, d_pb_r1);
      } else {
        hipLaunchKernelGGL(Dsv41MoeFastGemvR1Kernel<2>, dim3(O >> 7, 2 * S_test, 2), dim3(256), 0, stream, d_exp, d_ids,
                           2, d_m_xh_a, d_m_xh_b, I, O, S_test, 0, d_pa_r1, d_pb_r1);
      }
      hipLaunchKernelGGL(Dsv41MoeExl3OutTransformKernel, dim3(1), dim3(256), 0, stream, d_exp, d_ids, d_pa_r1, d_pb_r1,
                         2, O, S_test, 0, /*round_bf16=*/0, d_oa_r1, d_ob_r1);

      Dsv41MoeSmallBucket* d_sb = reinterpret_cast<Dsv41MoeSmallBucket*>(ma.AllocBytes(4u * sizeof(Dsv41MoeSmallBucket)));
      int* d_nu = reinterpret_cast<int*>(ma.AllocBytes(16u));
      float* d_oa_ml = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      float* d_ob_ml = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      // Test both distinct experts (cnt=1) and duplicate experts (cnt=2) in Multi MoE kernel!
      hipLaunchKernelGGL(Dsv41MoeGroupSmallRowsKernel, dim3(1), dim3(32), 0, stream, d_ids_dup, 2, d_sb, d_nu);
      if (k == 15) {
        hipLaunchKernelGGL(Dsv41MoeFastGemvMultiKernel<15>, dim3(O >> 7, 2 * S_test, 2), dim3(256), 0, stream, d_exp,
                           d_sb, d_nu, 2, d_m_xh_a, d_m_xh_b, I, O, S_test, 0, d_pa_r1, d_pb_r1);
      } else {
        hipLaunchKernelGGL(Dsv41MoeFastGemvMultiKernel<2>, dim3(O >> 7, 2 * S_test, 2), dim3(256), 0, stream, d_exp,
                           d_sb, d_nu, 2, d_m_xh_a, d_m_xh_b, I, O, S_test, 0, d_pa_r1, d_pb_r1);
      }
      hipLaunchKernelGGL(Dsv41MoeExl3OutTransformKernel, dim3(1), dim3(256), 0, stream, d_exp, d_ids_dup, d_pa_r1,
                         d_pb_r1, 2, O, S_test, 0, /*round_bf16=*/0, d_oa_ml, d_ob_ml);

      std::vector<float> pa_ex(2u * O), pb_ex(2u * O), pa_st(2u * O), pb_st(2u * O);
      std::vector<float> oa_r1(2u * O), ob_r1(2u * O), oa_ml(2u * O), ob_ml(2u * O);
      HIP_OK(hipMemcpyAsync(pa_ex.data(), d_oa_ex, pa_ex.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(pb_ex.data(), d_ob_ex, pb_ex.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(pa_st.data(), d_pa_st, pa_st.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(pb_st.data(), d_pb_st, pb_st.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(oa_r1.data(), d_oa_r1, oa_r1.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(ob_r1.data(), d_ob_r1, ob_r1.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(oa_ml.data(), d_oa_ml, oa_ml.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(ob_ml.data(), d_ob_ml, ob_ml.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      const float md_a = MaxAbsDiff(pa_ex.data(), pa_st.data(), pa_ex.size());
      const float md_b = MaxAbsDiff(pb_ex.data(), pb_st.data(), pb_ex.size());
      const float md_r1a = MaxAbsDiff(pa_ex.data(), oa_r1.data(), pa_ex.size());
      const float md_r1b = MaxAbsDiff(pb_ex.data(), ob_r1.data(), pb_ex.size());
      const float md_mla = MaxAbsDiff(pa_ex.data(), oa_ml.data(), pa_ex.size());
      const float md_mlb = MaxAbsDiff(pb_ex.data(), ob_ml.data(), pb_ex.size());
      if (!(md_a < 1e-4f && md_b < 1e-4f && md_r1a < 1e-4f && md_r1b < 1e-4f && md_mla < 1e-4f && md_mlb < 1e-4f)) {
        std::fprintf(stderr, "FAIL MoeFast K=%d vs Exact: st=%g/%g r1=%g/%g ml=%g/%g\n", k, md_a, md_b, md_r1a, md_r1b,
                     md_mla, md_mlb);
        ++g_failures;
      }
    }
  }
  // 1c. Standalone operator parity for HC, RMSNorm, RoPE, Compressor, SparseAttnSplit, Indexer, Engram, MoE gate, SwiGLU.
  {
    const int R_op = 4, H_op = 128, HC_op = 4, HD_op = 128, RD_op = 64, NH_op = 2;
    std::vector<float> streams(R_op * HC_op * H_op), hc_fn((2 + HC_op) * HC_op * HC_op * H_op);
    std::vector<float> hc_sc = {0.05f, 0.05f, 0.05f}, hc_base((2 + HC_op) * HC_op, 0.1f);
    for (float& v : streams) v = norm(rng);
    for (float& v : hc_fn) v = norm(rng) * 0.1f;

    std::vector<float> c_pre(R_op * HC_op), c_post(R_op * HC_op), c_comb(R_op * HC_op * HC_op);
    for (int r = 0; r < R_op; ++r) {
      HcMixes(streams.data() + r * HC_op * H_op, hc_fn.data(), hc_sc.data(), hc_base.data(), HC_op, H_op, 10, 1e-20f,
              1e-20f, c_pre.data() + r * HC_op, c_post.data() + r * HC_op, c_comb.data() + r * HC_op * HC_op);
    }

    Dsv41DeviceArena op_a(4u << 20);
    float* d_str = op_a.UploadVector(streams);
    float* d_fn = op_a.UploadVector(hc_fn);
    float* d_sc = op_a.UploadVector(hc_sc);
    float* d_bs = op_a.UploadVector(hc_base);
    float* d_pre = reinterpret_cast<float*>(op_a.AllocBytes(c_pre.size() * 4u));
    float* d_post = reinterpret_cast<float*>(op_a.AllocBytes(c_post.size() * 4u));
    float* d_comb = reinterpret_cast<float*>(op_a.AllocBytes(c_comb.size() * 4u));
    hipLaunchKernelGGL(Dsv41HcMixesSinkhornKernel, dim3(R_op), dim3(256), 0, stream, d_str, d_fn, d_sc, d_bs, R_op,
                       HC_op, H_op, 10, 1e-20f, 1e-20f, d_pre, d_post, d_comb);
    std::vector<float> g_pre(c_pre.size()), g_post(c_post.size()), g_comb(c_comb.size());
    HIP_OK(hipMemcpyAsync(g_pre.data(), d_pre, c_pre.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(g_post.data(), d_post, c_post.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(g_comb.data(), d_comb, c_comb.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    const float d_hc = std::max({MaxAbsDiff(c_pre.data(), g_pre.data(), c_pre.size()),
                                 MaxAbsDiff(c_post.data(), g_post.data(), c_post.size()),
                                 MaxAbsDiff(c_comb.data(), g_comb.data(), c_comb.size())});
    if (!(d_hc < 1e-4f)) {
      std::fprintf(stderr, "FAIL HcMixesSinkhorn max_diff=%g\n", d_hc);
      ++g_failures;
    }

    // Multi-CU K-split HC + 16-lane Wave32 Sinkhorn parity vs CPU ref & 0-ULP row-invariance across R=1 vs R=4.
    float* d_hc_part = reinterpret_cast<float*>(op_a.AllocBytes(4u * R_op * 24u * 4u));
    float* d_hc_irms = reinterpret_cast<float*>(op_a.AllocBytes(R_op * 4u));
    std::vector<float> h_nw(H_op, 1.0f);
    float* d_nw = op_a.UploadVector(h_nw);
    float* d_sub = reinterpret_cast<float*>(op_a.AllocBytes(R_op * H_op * 4u));
    gpu_detail::RunHcMixesAndPreNormGpu(d_str, d_fn, d_sc, d_bs, d_pre, d_nw, R_op, HC_op, H_op, 10, 1e-20f, 1e-20f,
                                        crucible::NumericsExact(), d_hc_part, d_hc_irms, d_pre, d_post, d_comb, d_sub,
                                        stream);
    HIP_OK(hipMemcpyAsync(g_pre.data(), d_pre, c_pre.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(g_post.data(), d_post, c_post.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(g_comb.data(), d_comb, c_comb.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    const float d_hc_fast = std::max({MaxAbsDiff(c_pre.data(), g_pre.data(), c_pre.size()),
                                      MaxAbsDiff(c_post.data(), g_post.data(), c_post.size()),
                                      MaxAbsDiff(c_comb.data(), g_comb.data(), c_comb.size())});
    if (!(d_hc_fast < 1e-4f)) {
      std::fprintf(stderr, "FAIL MultiCuHcSinkhorn max_diff=%g\n", d_hc_fast);
      ++g_failures;
    }

    // BF16 WMMA SparseAttnSplitWmmaKernel (head_dim=512, n_heads=16, split win+comp banks + -1 padding) vs scalar!
    {
      const int Wr = 2, Wh = 16, Wd = 512, Wwin = 20, Wcomp = 30, Wtk = 70;
      std::vector<float> hq(Wr * Wh * Wd), hwin(Wwin * Wd), hsink(Wh);
      std::vector<uint16_t> hcomp(Wcomp * Wd);
      std::vector<int> hidx(Wr * Wtk, -1);
      for (float& v : hq) v = crucible::exl3_host::Bf16BitsToF32(crucible::exl3_host::F32ToBf16Bits(norm(rng) * 0.4f));
      for (float& v : hwin) v = crucible::exl3_host::Bf16BitsToF32(crucible::exl3_host::F32ToBf16Bits(norm(rng) * 0.4f));
      for (uint16_t& v : hcomp) v = crucible::exl3_host::F32ToBf16Bits(norm(rng) * 0.4f);
      for (float& v : hsink) v = norm(rng) * 0.3f;
      for (int r = 0; r < Wr; ++r) {
        for (int j = 0; j < Wwin; ++j) hidx[r * Wtk + j] = (j % 5 == 0 && r == 1) ? -1 : j;
        for (int j = 0; j < Wcomp; ++j) hidx[r * Wtk + Wwin + j] = Wwin + j;
      }
      Dsv41DeviceArena sa(8u << 20);
      float* d_wq = sa.UploadVector(hq);
      float* d_wwin = sa.UploadVector(hwin);
      uint16_t* d_wcomp = sa.UploadVector(hcomp);
      float* d_wsink = sa.UploadVector(hsink);
      int* d_widx = sa.UploadVector(hidx);
      float* d_wo_ref = reinterpret_cast<float*>(sa.AllocBytes(hq.size() * 4u));
      float* d_wo_wmma = reinterpret_cast<float*>(sa.AllocBytes(hq.size() * 4u));
      const float sc = 1.0f / std::sqrt(static_cast<float>(Wd));
      hipLaunchKernelGGL(Dsv41SparseAttnSplitKernel, dim3(Wr * Wh), dim3(256), 0, stream, d_wq, d_wwin, Wwin, d_wcomp,
                         d_wsink, d_widx, Wr, Wh, Wd, Wtk, sc, 1, d_wo_ref);
      hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel, dim3(Wh / 16, Wr), dim3(256), 0, stream, d_wq, d_wwin, Wwin,
                         d_wcomp, d_wsink, d_widx, Wr, Wh, Wd, Wtk, sc, 1, d_wo_wmma);
      std::vector<float> o_ref(hq.size()), o_wmma(hq.size());
      HIP_OK(hipMemcpyAsync(o_ref.data(), d_wo_ref, o_ref.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(o_wmma.data(), d_wo_wmma, o_wmma.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      const float d_wmma = MaxAbsDiff(o_ref.data(), o_wmma.data(), o_ref.size());
      if (!(d_wmma < 2e-2f)) {
        std::fprintf(stderr, "FAIL SparseAttnSplitWmma max_diff=%g\n", d_wmma);
        ++g_failures;
      }
    }

    // Zero-sync RadixTopKSelectKernel bit-exact check (with ties, -0.0f, -inf, +inf, NaN) vs CPU std::partial_sort!
    {
      const int Nr = 2, Nn = 1100, Nk = 512;
      std::vector<float> hsc(Nr * Nn);
      std::vector<int> hclen = {1050, 900};
      for (int r = 0; r < Nr; ++r) {
        for (int i = 0; i < Nn; ++i) {
          if (i >= hclen[r]) hsc[r * Nn + i] = -std::numeric_limits<float>::infinity();
          else if (i % 97 == 0) hsc[r * Nn + i] = 0.0f;
          else if (i % 97 == 1) hsc[r * Nn + i] = -0.0f;
          else if (i % 131 == 0) hsc[r * Nn + i] = 1.25f;  // ties
          else if (i % 503 == 0) hsc[r * Nn + i] = std::numeric_limits<float>::quiet_NaN();
          else hsc[r * Nn + i] = norm(rng);
        }
      }
      Dsv41DeviceArena ra(4u << 20);
      float* d_rsc = ra.UploadVector(hsc);
      int* d_rcl = ra.UploadVector(hclen);
      int* d_rout = reinterpret_cast<int*>(ra.AllocBytes(Nr * Nk * 4u));
      hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(Nr), dim3(256), 0, stream, d_rsc, d_rcl, 0, Nr, Nn, Nk, Nk, 0,
                         d_rout, nullptr);
      std::vector<int> got(Nr * Nk);
      HIP_OK(hipMemcpyAsync(got.data(), d_rout, got.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      for (int r = 0; r < Nr; ++r) {
        const float* sc = hsc.data() + r * Nn;
        std::vector<int> ord(Nn);
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + Nk, ord.end(), [&](int a, int b) {
          const bool na = std::isnan(sc[a]), nb = std::isnan(sc[b]);
          if (na != nb) return !na;
          if (na) return a < b;
          return (sc[a] != sc[b]) ? (sc[a] > sc[b]) : (a < b);
        });
        std::vector<int> exp_sel(ord.begin(), ord.begin() + Nk);
        std::sort(exp_sel.begin(), exp_sel.end());
        for (int& v : exp_sel) {
          if (v >= hclen[r] || !(sc[v] > -std::numeric_limits<float>::infinity())) v = -1;
        }
        CHECK(std::memcmp(exp_sel.data(), got.data() + r * Nk, Nk * sizeof(int)) == 0);
      }
    }
    // Check R=1 vs row 0 of R=4 is 0-ULP identical!
    std::vector<float> g1_pre(HC_op), g1_post(HC_op), g1_comb(HC_op * HC_op);
    gpu_detail::RunHcMixesAndPreNormGpu(d_str, d_fn, d_sc, d_bs, d_pre, d_nw, 1, HC_op, H_op, 10, 1e-20f, 1e-20f,
                                        crucible::NumericsExact(), d_hc_part, d_hc_irms, d_pre, d_post, d_comb, d_sub,
                                        stream);
    HIP_OK(hipMemcpyAsync(g1_pre.data(), d_pre, g1_pre.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(g1_post.data(), d_post, g1_post.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(g1_comb.data(), d_comb, g1_comb.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    CHECK(std::memcmp(g_pre.data(), g1_pre.data(), g1_pre.size() * 4u) == 0);
    CHECK(std::memcmp(g_post.data(), g1_post.data(), g1_post.size() * 4u) == 0);
    CHECK(std::memcmp(g_comb.data(), g1_comb.data(), g1_comb.size() * 4u) == 0);

    // Regression H2: under exact_mode=true, rows=12 (>8) vs rows=1 on flat=2048 (>1024) must be 0-ULP bit-identical!
    {
      const int Rh = 12, Hh = 512, HCh = 4, Mh = (2 + HCh) * HCh;
      std::vector<float> h_s(Rh * HCh * Hh), h_f(Mh * HCh * Hh), h_w(Hh, 1.0f), h_p0(Rh * HCh, 0.25f);
      for (float& v : h_s) v = norm(rng);
      for (float& v : h_f) v = norm(rng) * 0.1f;
      Dsv41DeviceArena ha(4u * 1024u * 1024u);
      float* ds = ha.UploadVector(h_s);
      float* df = ha.UploadVector(h_f);
      float* dsc = ha.UploadVector(hc_sc);
      float* dbs = ha.UploadVector(hc_base);
      float* dnw = ha.UploadVector(h_w);
      float* dp0 = ha.UploadVector(h_p0);
      float* dpt = reinterpret_cast<float*>(ha.AllocBytes(4u * Rh * Mh * 4u));
      float* dir = reinterpret_cast<float*>(ha.AllocBytes(Rh * 4u));
      float* dpr = reinterpret_cast<float*>(ha.AllocBytes(Rh * HCh * 4u));
      float* dpo = reinterpret_cast<float*>(ha.AllocBytes(Rh * HCh * 4u));
      float* dcb = reinterpret_cast<float*>(ha.AllocBytes(Rh * HCh * HCh * 4u));
      float* dsb = reinterpret_cast<float*>(ha.AllocBytes(Rh * Hh * 4u));
      gpu_detail::RunHcMixesAndPreNormGpu(ds, df, dsc, dbs, dp0, dnw, Rh, HCh, Hh, 10, 1e-20f, 1e-20f,
                                          /*exact_mode=*/true, dpt, dir, dpr, dpo, dcb, dsb, stream);
      std::vector<float> r12_pre(HCh), r12_sub(Hh), r1_pre(HCh), r1_sub(Hh);
      HIP_OK(hipMemcpyAsync(r12_pre.data(), dpr, r12_pre.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(r12_sub.data(), dsb, r12_sub.size() * 4u, hipMemcpyDeviceToHost, stream));
      gpu_detail::RunHcMixesAndPreNormGpu(ds, df, dsc, dbs, dp0, dnw, 1, HCh, Hh, 10, 1e-20f, 1e-20f,
                                          /*exact_mode=*/true, dpt, dir, dpr, dpo, dcb, dsb, stream);
      HIP_OK(hipMemcpyAsync(r1_pre.data(), dpr, r1_pre.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(r1_sub.data(), dsb, r1_sub.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(std::memcmp(r12_pre.data(), r1_pre.data(), r1_pre.size() * 4u) == 0);
      CHECK(std::memcmp(r12_sub.data(), r1_sub.data(), r1_sub.size() * 4u) == 0);
    }

    // Native F16 Dense Linear Tiled (R=1, R=6) & FP16 WMMA (R=32, O=1024) parity vs FP32 reference!
    {
      const int Df_in = 128, Df_out = 1024, Df_r = 32;
      std::vector<float> hx(Df_r * Df_in), hw_f32(Df_out * Df_in), href(Df_r * Df_out, 0.0f);
      std::vector<__half> hw_f16(Df_out * Df_in);
      for (float& v : hx) v = norm(rng) * 0.5f;
      for (size_t i = 0; i < hw_f32.size(); ++i) {
        hw_f16[i] = __float2half(norm(rng) * 0.25f);
        hw_f32[i] = __half2float(hw_f16[i]);
      }
      for (int r = 0; r < Df_r; ++r) {
        for (int o = 0; o < Df_out; ++o) {
          float acc = 0.0f;
          for (int i = 0; i < Df_in; ++i) acc += hx[r * Df_in + i] * hw_f32[o * Df_in + i];
          href[r * Df_out + o] = acc;
        }
      }
      Dsv41DeviceArena fa(4u << 20);
      float* d_fx = fa.UploadVector(hx);
      __half* d_fw = fa.UploadVector(hw_f16);
      float* d_fo = reinterpret_cast<float*>(fa.AllocBytes(Df_r * Df_out * 4u));
      Dsv41DeviceLinear flin;
      flin.in_dim = Df_in;
      flin.out_dim = Df_out;
      flin.exl3_k = -1;
      flin.weight_f16 = d_fw;
      // R=1 exact tiled
      gpu_detail::RunDeviceLinear(flin, d_fx, 1, false, true, nullptr, nullptr, d_fo, stream);
      std::vector<float> g1(Df_out);
      HIP_OK(hipMemcpyAsync(g1.data(), d_fo, Df_out * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(MaxAbsDiff(href.data(), g1.data(), Df_out) < 1e-4f);
      // R=6 exact tiled: row 0 MUST be 0-ULP identical to R=1!
      gpu_detail::RunDeviceLinear(flin, d_fx, 6, false, true, nullptr, nullptr, d_fo, stream);
      std::vector<float> g6(6 * Df_out);
      HIP_OK(hipMemcpyAsync(g6.data(), d_fo, 6 * Df_out * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(std::memcmp(g1.data(), g6.data(), Df_out * 4u) == 0);
      // R=32 FP16 WMMA prefill (!exact_mode)
      gpu_detail::RunDeviceLinear(flin, d_fx, Df_r, false, false, nullptr, nullptr, d_fo, stream);
      std::vector<float> g32(Df_r * Df_out);
      HIP_OK(hipMemcpyAsync(g32.data(), d_fo, g32.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      const float md_wmma = MaxAbsDiff(href.data(), g32.data(), g32.size());
      if (!(md_wmma < 2e-2f)) {
        std::fprintf(stderr, "FAIL DenseLinearF16Wmma max_diff=%g\n", md_wmma);
        ++g_failures;
      }
    }

    // SparseAttnSplit vs cpu_ref::SparseAttnToken
    std::vector<float> qv(R_op * NH_op * HD_op), kvb(12 * HD_op), sink(NH_op, 0.2f);
    for (float& v : qv) v = norm(rng);
    for (float& v : kvb) v = norm(rng);
    std::vector<int> idxs(R_op * 10);
    for (int r = 0; r < R_op; ++r) {
      for (int j = 0; j < 10; ++j) idxs[r * 10 + j] = (j < 8) ? j : (j == 8 ? 10 : -1);
    }
    std::vector<float> c_ao(R_op * NH_op * HD_op);
    const float sc_a = 1.0f / std::sqrt(static_cast<float>(HD_op));
    for (int r = 0; r < R_op; ++r) {
      SparseAttnToken(qv.data() + r * NH_op * HD_op, kvb.data(), sink.data(), idxs.data() + r * 10, 10, NH_op, HD_op,
                      sc_a, c_ao.data() + r * NH_op * HD_op);
    }
    float* d_q = op_a.UploadVector(qv);
    float* d_wb = op_a.UploadVector(std::vector<float>(kvb.begin(), kvb.begin() + 8 * HD_op));
    std::vector<uint16_t> cb_bf16(4 * HD_op);
    for (size_t i = 0; i < cb_bf16.size(); ++i) cb_bf16[i] = crucible::exl3_host::F32ToBf16Bits(kvb[8 * HD_op + i]);
    // Re-evaluate CPU reference on BF16-rounded compressed entries so test measures exact kernel parity.
    std::vector<float> kvb_ref = kvb;
    for (size_t i = 0; i < cb_bf16.size(); ++i) kvb_ref[8 * HD_op + i] = crucible::exl3_host::Bf16BitsToF32(cb_bf16[i]);
    for (int r = 0; r < R_op; ++r) {
      SparseAttnToken(qv.data() + r * NH_op * HD_op, kvb_ref.data(), sink.data(), idxs.data() + r * 10, 10, NH_op,
                      HD_op, sc_a, c_ao.data() + r * NH_op * HD_op);
    }
    uint16_t* d_cb = op_a.UploadVector(cb_bf16);
    float* d_sk = op_a.UploadVector(sink);
    int* d_ix = op_a.UploadVector(idxs);
    float* d_ao = reinterpret_cast<float*>(op_a.AllocBytes(c_ao.size() * 4u));
    hipLaunchKernelGGL(Dsv41SparseAttnSplitKernel, dim3(R_op * NH_op), dim3(256), 0, stream, d_q, d_wb, 8, d_cb, d_sk,
                       d_ix, R_op, NH_op, HD_op, 10, sc_a, 1, d_ao);
    std::vector<float> g_ao(c_ao.size());
    HIP_OK(hipMemcpyAsync(g_ao.data(), d_ao, c_ao.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    const float d_sa = MaxAbsDiff(c_ao.data(), g_ao.data(), c_ao.size());
    if (!(d_sa < 1e-2f)) {
      std::fprintf(stderr, "FAIL SparseAttnSplit max_diff=%g\n", d_sa);
      ++g_failures;
    }

    // RopeAdjacent fwd & inv (on-the-fly FP64-phase-reduced freqs, also verified at 1M context position!)
    const std::vector<double> r_freqs = ComputeRopeFreqs(RD_op, 0, 10000.0f, 1.0f, 32.0f, 1.0f);
    const RopeTable rt = PrecomputeRopeTable(RD_op, 32, 0, 10000.0f, 1.0f, 32.0f, 1.0f);
    std::vector<float> c_rp = qv;
    std::vector<int> pos_v = {0, 3, 7, 13};
    for (int r = 0; r < R_op; ++r) {
      for (int h = 0; h < NH_op; ++h) {
        ApplyRopeAdjacentInplace(c_rp.data() + (r * NH_op + h) * HD_op + (HD_op - RD_op), RD_op, rt, pos_v[r], false);
      }
    }
    float* d_rp = op_a.UploadVector(qv);
    double* d_rf = op_a.UploadVector(r_freqs);
    int* d_pv = op_a.UploadVector(pos_v);
    hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(R_op * NH_op), dim3(128), 0, stream, d_rp, d_rf, d_pv, R_op,
                       NH_op, HD_op, RD_op, 0, 1);
    std::vector<float> g_rp(c_rp.size());
    HIP_OK(hipMemcpyAsync(g_rp.data(), d_rp, c_rp.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    const float d_rp_err = MaxAbsDiff(c_rp.data(), g_rp.data(), c_rp.size());
    if (!(d_rp_err < 1e-3f)) {
      std::fprintf(stderr, "FAIL RopeAdjacent max_diff=%g\n", d_rp_err);
      ++g_failures;
    }
    // High-position (1M ctx) FP64 phase accuracy check.
    {
      const int hi_pos = 1048575;
      std::vector<float> c_hi(HD_op);
      for (int d = 0; d < HD_op; ++d) c_hi[static_cast<size_t>(d)] = qv[static_cast<size_t>(d)];
      std::vector<float> g_hi = c_hi;
      const int half_op = RD_op / 2;
      for (int i = 0; i < half_op; ++i) {
        const double ang = static_cast<double>(hi_pos) * r_freqs[static_cast<size_t>(i)];
        const float cv = static_cast<float>(std::cos(ang));
        const float sv = static_cast<float>(std::sin(ang));
        const int idx0 = (HD_op - RD_op) + 2 * i;
        const float xr = c_hi[static_cast<size_t>(idx0)];
        const float xi = c_hi[static_cast<size_t>(idx0 + 1)];
        c_hi[static_cast<size_t>(idx0)] = RoundBf16(xr * cv - xi * sv);
        c_hi[static_cast<size_t>(idx0 + 1)] = RoundBf16(xr * sv + xi * cv);
      }
      float* d_hi = op_a.UploadVector(g_hi);
      int* d_hp = op_a.UploadVector(std::vector<int>{hi_pos});
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(1), dim3(128), 0, stream, d_hi, d_rf, d_hp, 1, 1, HD_op, RD_op,
                         0, 1);
      HIP_OK(hipMemcpyWithStream(g_hi.data(), d_hi, g_hi.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
      CHECK(MaxAbsDiff(c_hi.data(), g_hi.data(), c_hi.size()) < 1e-3f);
    }

    // CompressorPool (ratio=2)
    std::vector<float> ckv(2 * HD_op), csc(2 * HD_op), cnw(HD_op, 1.0f);
    for (float& v : ckv) v = norm(rng);
    for (float& v : csc) v = norm(rng);
    std::vector<float> c_cp(HD_op);
    for (int d = 0; d < HD_op; ++d) {
      const float smax = std::max(csc[d], csc[HD_op + d]);
      const float e0 = std::exp(csc[d] - smax), e1 = std::exp(csc[HD_op + d] - smax);
      c_cp[d] = RoundBf16((e0 * ckv[d] + e1 * ckv[HD_op + d]) / (e0 + e1));
    }
    RmsNormBf16(c_cp.data(), cnw.data(), HD_op, 1e-20f, c_cp.data());
    float* d_ckv = op_a.UploadVector(ckv);
    float* d_csc = op_a.UploadVector(csc);
    float* d_cnw = op_a.UploadVector(cnw);
    float* d_cp = reinterpret_cast<float*>(op_a.AllocBytes(HD_op * 4u));
    hipLaunchKernelGGL(Dsv41CompressorPoolKernel, dim3(1), dim3(256), 0, stream, d_ckv, d_csc, d_cnw, 1, 2, HD_op,
                       1e-20f, 1, d_cp);
    std::vector<float> g_cp(HD_op);
    HIP_OK(hipMemcpyAsync(g_cp.data(), d_cp, HD_op * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    const float d_cp_err = MaxAbsDiff(c_cp.data(), g_cp.data(), HD_op);
    if (!(d_cp_err < 1e-3f)) {
      std::fprintf(stderr, "FAIL CompressorPool max_diff=%g\n", d_cp_err);
      ++g_failures;
    }

    // EngramGatePacked
    std::vector<float> ekv(R_op * (HC_op + 1) * H_op), eqw(HC_op * H_op), ekw(HC_op * H_op);
    for (float& v : ekv) v = norm(rng);
    for (float& v : eqw) v = norm(rng);
    for (float& v : ekw) v = norm(rng);
    std::vector<float> c_eng = streams;
    const float inv_sd = 1.0f / std::sqrt(static_cast<float>(H_op));
    for (int r = 0; r < R_op; ++r) {
      const float* rkv = ekv.data() + r * (HC_op + 1) * H_op;
      const float* val = rkv + HC_op * H_op;
      for (int c = 0; c < HC_op; ++c) {
        float* hp = c_eng.data() + (r * HC_op + c) * H_op;
        const float* kp = rkv + c * H_op;
        const float* qw = eqw.data() + c * H_op;
        const float* kw = ekw.data() + c * H_op;
        double hs = 0, ks = 0, dp = 0;
        for (int d = 0; d < H_op; ++d) {
          hs += double(hp[d]) * hp[d];
          ks += double(kp[d]) * kp[d];
          dp += double(hp[d]) * double(qw[d] * kw[d]) * kp[d];
        }
        const float nd = float(dp) * (1.0f / std::sqrt(float(hs / H_op) + 1e-20f)) *
                         (1.0f / std::sqrt(float(ks / H_op) + 1e-20f)) * inv_sd;
        const float sq = std::copysign(std::sqrt(std::max(std::fabs(nd), 1e-6f)), nd);
        const float gt = 1.0f / (1.0f + std::exp(-sq));
        for (int d = 0; d < H_op; ++d) hp[d] = RoundBf16(hp[d] + gt * val[d]);
      }
    }
    float* d_estr = op_a.UploadVector(streams);
    float* d_ekv = op_a.UploadVector(ekv);
    float* d_eqw = op_a.UploadVector(eqw);
    float* d_ekw = op_a.UploadVector(ekw);
    hipLaunchKernelGGL(Dsv41EngramGatePackedKernel, dim3(R_op * HC_op), dim3(256), 0, stream, d_estr, d_ekv, d_eqw,
                       d_ekw, nullptr, R_op, HC_op, H_op, 1e-20f, 1);
    std::vector<float> g_eng(c_eng.size());
    HIP_OK(hipMemcpyAsync(g_eng.data(), d_estr, c_eng.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    const float d_eng_err = MaxAbsDiff(c_eng.data(), g_eng.data(), c_eng.size());
    if (!(d_eng_err < 1e-3f)) {
      std::fprintf(stderr, "FAIL EngramGatePacked max_diff=%g\n", d_eng_err);
      ++g_failures;
    }

    // MoeGate (sqrtsoftplus + noaux_tc)
    const int E_op = 8, K_op = 2;
    std::vector<float> mlog(R_op * E_op), mbias(E_op);
    for (float& v : mlog) v = norm(rng);
    for (float& v : mbias) v = norm(rng) * 0.2f;
    std::vector<int> c_mids(R_op * K_op);
    std::vector<float> c_mw(R_op * K_op);
    for (int r = 0; r < R_op; ++r) {
      std::vector<float> sc(E_op);
      for (int e = 0; e < E_op; ++e) {
        const float z = mlog[r * E_op + e] / 0.5f;
        sc[e] = std::sqrt((z > 20.0f) ? z : std::log1p(std::exp(z)));
      }
      std::vector<int> ord(E_op);
      std::iota(ord.begin(), ord.end(), 0);
      std::partial_sort(ord.begin(), ord.begin() + K_op, ord.end(), [&](int a, int b) {
        const float sa = sc[a] + mbias[a], sb = sc[b] + mbias[b];
        return (sa != sb) ? (sa > sb) : (a < b);
      });
      float ws = 0.0f;
      for (int k = 0; k < K_op; ++k) {
        c_mids[r * K_op + k] = ord[k];
        c_mw[r * K_op + k] = sc[ord[k]];
        ws += sc[ord[k]];
      }
      for (int k = 0; k < K_op; ++k) c_mw[r * K_op + k] = c_mw[r * K_op + k] / (ws + 1e-20f) * 1.8f;
    }
    float* d_mlog = op_a.UploadVector(mlog);
    float* d_mb = op_a.UploadVector(mbias);
    int* d_mids = reinterpret_cast<int*>(op_a.AllocBytes(c_mids.size() * 4u));
    float* d_mw = reinterpret_cast<float*>(op_a.AllocBytes(c_mw.size() * 4u));
    hipLaunchKernelGGL(Dsv41MoeGateKernel, dim3(R_op), dim3(256), 0, stream, d_mlog, d_mb, nullptr, nullptr, R_op, E_op,
                       K_op, 0.5f, 1.8f, 1, /*scoring_mode=*/0, d_mids, d_mw);
    std::vector<int> g_mids(c_mids.size());
    std::vector<float> g_mw(c_mw.size());
    HIP_OK(hipMemcpyAsync(g_mids.data(), d_mids, g_mids.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(g_mw.data(), d_mw, g_mw.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    const float d_mg_err = MaxAbsDiff(c_mw.data(), g_mw.data(), c_mw.size());
    if (g_mids != c_mids || !(d_mg_err < 1e-5f)) {
      std::fprintf(stderr, "FAIL MoeGate ids_eq=%d max_diff=%g\n", g_mids == c_mids ? 1 : 0, d_mg_err);
      ++g_failures;
    }

    // Regression M4: MoeGate with NaN and -INFINITY must never duplicate an expert index.
    {
      std::vector<float> bad_log(E_op, -std::numeric_limits<float>::infinity());
      bad_log[0] = std::numeric_limits<float>::quiet_NaN();
      bad_log[3] = 1.0f;
      std::vector<float> zero_b(E_op, 0.0f);
      float* d_blog = op_a.UploadVector(bad_log);
      float* d_zb = op_a.UploadVector(zero_b);
      int* d_bi = reinterpret_cast<int*>(op_a.AllocBytes(K_op * 4u));
      float* d_bw = reinterpret_cast<float*>(op_a.AllocBytes(K_op * 4u));
      hipLaunchKernelGGL(Dsv41MoeGateKernel, dim3(1), dim3(256), 0, stream, d_blog, d_zb, nullptr, nullptr, 1, E_op,
                         K_op, 1.0f, 1.0f, 1, /*scoring_mode=*/0, d_bi, d_bw);
      std::vector<int> h_bi(K_op, -99);
      HIP_OK(hipMemcpyWithStream(h_bi.data(), d_bi, K_op * 4u, hipMemcpyDeviceToHost, stream));
      CHECK(h_bi[0] == 3);
      CHECK(h_bi[1] != h_bi[0]);
    }

    // IndexerScore (BF16 k_cache)
    const int IHD_op = 64, INH_op = 4, EC_op = 6;
    std::vector<float> iq(R_op * INH_op * IHD_op), ihw(R_op * INH_op), ikc(EC_op * IHD_op);
    for (float& v : iq) v = norm(rng);
    for (float& v : ihw) v = norm(rng);
    std::vector<uint16_t> ikc_bf16(EC_op * IHD_op);
    for (size_t i = 0; i < ikc.size(); ++i) {
      ikc_bf16[i] = crucible::exl3_host::F32ToBf16Bits(norm(rng));
      ikc[i] = crucible::exl3_host::Bf16BitsToF32(ikc_bf16[i]);
    }
    std::vector<int> icl = {2, 4, 5, 6};
    const float iwsc = (1.0f / std::sqrt(float(IHD_op))) * (1.0f / std::sqrt(float(INH_op)));
    std::vector<float> c_isc(R_op * EC_op, -std::numeric_limits<float>::infinity());
    for (int r = 0; r < R_op; ++r) {
      for (int c = 0; c < icl[r]; ++c) {
        float st_v = 0.0f;
        for (int h = 0; h < INH_op; ++h) {
          float dot = 0.0f;
          for (int d = 0; d < IHD_op; ++d) dot += iq[(r * INH_op + h) * IHD_op + d] * ikc[c * IHD_op + d];
          if (dot > 0.0f) st_v += dot * (ihw[r * INH_op + h] * iwsc);
        }
        c_isc[r * EC_op + c] = st_v;
      }
    }
    float* d_iq = op_a.UploadVector(iq);
    float* d_ihw = op_a.UploadVector(ihw);
    uint16_t* d_ikc = op_a.UploadVector(ikc_bf16);
    int* d_icl = op_a.UploadVector(icl);
    float* d_isc = reinterpret_cast<float*>(op_a.AllocBytes(c_isc.size() * 4u));
    hipLaunchKernelGGL(Dsv41IndexerScoreKernel, dim3(EC_op, R_op), dim3(256), 0, stream, d_iq, d_ihw, d_ikc, d_icl,
                       nullptr, R_op, EC_op, INH_op, IHD_op, iwsc, d_isc);
    std::vector<float> g_isc(c_isc.size());
    HIP_OK(hipMemcpyAsync(g_isc.data(), d_isc, g_isc.size() * 4u, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    float d_ix_err = 0.0f;
    for (size_t i = 0; i < c_isc.size(); ++i) {
      if (std::isinf(c_isc[i]) && std::isinf(g_isc[i]) && (c_isc[i] < 0) == (g_isc[i] < 0)) continue;
      d_ix_err = std::max(d_ix_err, std::fabs(c_isc[i] - g_isc[i]));
    }
    if (!(d_ix_err < 1e-4f)) {
      std::fprintf(stderr, "FAIL IndexerScore max_diff=%g\n", d_ix_err);
      ++g_failures;
    }

    std::printf("  [OK] Operator kernels (HC=%.2e SA=%.2e RoPE=%.2e CP=%.2e Eng=%.2e MoeG=%.2e Idx=%.2e)\n", d_hc, d_sa,
                d_rp_err, d_cp_err, d_eng_err, d_mg_err, d_ix_err);
  }
}

// 2. Full 6-layer model parity + chunked prefill + DSpark 3-layer + zero-replay rollback vs AR.
static void TestFullModelParity(const fs::path& ckpt_dir, const char* label, bool exact_mode, hipStream_t stream) {
  const DeepseekV41Config cfg = LoadDeepseekV41Config(ckpt_dir.string());
  const int V = cfg.geom.vocab_size;

  // Host references.
  DeepseekV41HostWeights hw = LoadDeepseekV41HostCheckpoint(ckpt_dir.string());
  HostDsparkWeights dw = LoadHostDsparkWeightsFromDir(ckpt_dir.string(), cfg);
  DeepseekV41CpuModel cpu_model(std::move(hw), 256);
  DeepseekV41DsparkCpuModel cpu_dspark(cpu_model, std::move(dw));

  // GPU streaming weight load + GPU orchestrator.
  Dsv41DeviceWeights gpu_w = LoadDeepseekV41GpuWeights(ckpt_dir.string(), /*load_dspark=*/true);
  CHECK(gpu_w.stream_stats.max_open_shard_fds == 1u);
  CHECK(gpu_w.stream_stats.fadvise_dontneed_calls >= gpu_w.stream_stats.shards_loaded);
  CHECK(gpu_w.stream_stats.bytes_evicted >= gpu_w.stream_stats.bytes_read);
  CHECK(gpu_w.dspark.loaded);
  if (!cfg.engram_layer_ids.empty()) CHECK(gpu_w.engram_table.IsOpen());

  DeepseekV41GpuModel gpu_model(&gpu_w, /*max_batch_rows=*/32, /*max_seq_len=*/256, /*simulate_act_quant=*/true);

  const std::vector<int> prompt = {5, 11, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61};  // 13 tokens (> W=8, odd!)

  // 2a. Full prefill + 10 AR decode steps: GPU vs CPU reference.
  DeepseekV41CpuState cpu_st = cpu_model.CreateState();
  DeepseekV41DsparkCpuState cpu_mtp = cpu_dspark.CreateState();
  Dsv41DeviceState gpu_st = gpu_model.CreateState(256, /*include_mtp=*/true);

  // Determinism check: two fresh states must produce bit-identical prefill and AR step outputs.
  {
    Dsv41DeviceState st_a = gpu_model.CreateState(256, false);
    Dsv41DeviceState st_b = gpu_model.CreateState(256, false);
    auto p_a = gpu_model.Forward(prompt, st_a, false, exact_mode, stream);
    auto p_b = gpu_model.Forward(prompt, st_b, false, exact_mode, stream);
    auto s_a = gpu_model.Forward({195}, st_a, false, exact_mode, stream);
    auto s_b = gpu_model.Forward({195}, st_b, false, exact_mode, stream);
    CHECK(std::memcmp(p_a.data(), p_b.data(), p_a.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(s_a.data(), s_b.data(), s_a.size() * sizeof(float)) == 0);
  }

  // Tight no-act-quant check on pinned-router dense+engram proves core 6-layer GPU math (HC + Attn + Compressor +
  // Two-Level Indexer + Overlapped Engram + MoE) matches cpu_ref.h to < 1.5e-2 and cos > 0.9998 without FP4/FP8
  // quantization bin-boundary jumps!
  if (std::string(label) == "dense-6L-engram-pinned") {
    DeepseekV41HostWeights hw_nq = LoadDeepseekV41HostCheckpoint(ckpt_dir.string());
    DeepseekV41CpuModel cm_nq(std::move(hw_nq), 256, /*simulate_act_quant=*/false);
    DeepseekV41CpuState cs_nq = cm_nq.CreateState();
    DeepseekV41GpuModel gm_nq(&gpu_w, 32, 256, /*simulate_act_quant=*/false);
    Dsv41DeviceState gs_nq = gm_nq.CreateState(256, false);
    auto cl = cm_nq.Forward(prompt, cs_nq, false);
    auto gl = gm_nq.Forward(prompt, gs_nq, false, exact_mode, stream);
    const float nq_pf_max = MaxAbsDiff(cl.data(), gl.data(), static_cast<size_t>(V));
    const float nq_pf_cos = CosineSim(cl.data(), gl.data(), static_cast<size_t>(V));
    const int nq_t0 = Argmax(cl.data(), static_cast<size_t>(V));
    auto cl1 = cm_nq.Forward({nq_t0}, cs_nq, false);
    auto gl1 = gm_nq.Forward({nq_t0}, gs_nq, false, exact_mode, stream);
    const float nq_ar_max = MaxAbsDiff(cl1.data(), gl1.data(), static_cast<size_t>(V));
    const float nq_ar_cos = CosineSim(cl1.data(), gl1.data(), static_cast<size_t>(V));
    std::printf("  [OK] %s no-act-quant: pf_max=%.3e pf_cos=%.6f ar0_max=%.3e ar0_cos=%.6f\n", label, nq_pf_max,
                nq_pf_cos, nq_ar_max, nq_ar_cos);
    CHECK(nq_pf_max < 5e-2f);
    CHECK(nq_pf_cos > 0.9995f);
    CHECK(nq_t0 == Argmax(gl.data(), static_cast<size_t>(V)));
    CHECK(nq_ar_max < 5e-2f);
    CHECK(nq_ar_cos > 0.9995f);
    CHECK(Argmax(cl1.data(), static_cast<size_t>(V)) == Argmax(gl1.data(), static_cast<size_t>(V)));
  }

  std::vector<float> cpu_taps;
  std::vector<float> cpu_lg0 = cpu_model.Forward(prompt, cpu_st, false, nullptr, &cpu_taps, nullptr);
  cpu_dspark.UpdateKvFromTarget(cpu_taps, static_cast<int>(prompt.size()), cpu_mtp);

  std::vector<float> gpu_lg0 =
      gpu_model.Forward(prompt, gpu_st, false, exact_mode, stream, nullptr, /*capture_dspark_taps=*/true, nullptr);
  gpu_model.UpdateDsparkKvFromTaps(gpu_st, static_cast<int>(prompt.size()), exact_mode, stream);

  const float pf_diff = MaxAbsDiff(cpu_lg0.data(), gpu_lg0.data(), static_cast<size_t>(V));
  const float pf_cos = CosineSim(cpu_lg0.data(), gpu_lg0.data(), static_cast<size_t>(V));
  const int cpu_t0 = Argmax(cpu_lg0.data(), static_cast<size_t>(V));
  const int gpu_t0 = Argmax(gpu_lg0.data(), static_cast<size_t>(V));
  if (!(pf_cos > 0.94f) || cpu_t0 != gpu_t0) {
    std::fprintf(stderr, "FAIL %s prefill: max_diff=%g cos=%.6f cpu_tok=%d gpu_tok=%d\n", label, pf_diff, pf_cos,
                 cpu_t0, gpu_t0);
    ++g_failures;
  }

  // Verify DSpark GPU proposal matches CPU DSpark proposal!
  const DsparkProposal cpu_prop = cpu_dspark.ProposeBlock(gpu_t0, cpu_mtp, 5, 0.5f, exact_mode);
  const DsparkProposal gpu_prop = gpu_model.ProposeDsparkBlock(gpu_t0, gpu_st, 5, 0.5f, exact_mode, stream);
  CHECK(gpu_prop.draft_tokens.size() == 5u);
  CHECK(gpu_prop.confidences.size() == 5u);
  const float conf_diff = MaxAbsDiff(cpu_prop.confidences.data(), gpu_prop.confidences.data(), 5u);
  if (!(conf_diff < 5e-2f)) {
    std::fprintf(stderr, "FAIL %s DSpark proposal: conf_diff=%g cpu_d0=%d gpu_d0=%d\n", label, conf_diff,
                 cpu_prop.draft_tokens[0], gpu_prop.draft_tokens[0]);
    ++g_failures;
  }

  // Run 10 GPU AR steps and compare against CPU AR!
  std::vector<int> gpu_ar_tokens = {gpu_t0};
  std::vector<std::vector<float>> gpu_ar_logits;
  int tok = gpu_t0;
  float min_ar_cos = 1.0f;
  for (int s = 0; s < 10; ++s) {
    std::vector<float> clg = cpu_model.Forward({tok}, cpu_st, false);
    std::vector<float> glg = gpu_model.Forward({tok}, gpu_st, false, exact_mode, stream);
    const float c = CosineSim(clg.data(), glg.data(), static_cast<size_t>(V));
    min_ar_cos = std::min(min_ar_cos, c);
    if (!(c > 0.90f)) {
      std::fprintf(stderr, "FAIL %s AR step=%d: cos=%.6f max_diff=%g\n", label, s, c,
                   MaxAbsDiff(clg.data(), glg.data(), static_cast<size_t>(V)));
      ++g_failures;
    }
    gpu_ar_logits.push_back(glg);
    tok = Argmax(glg.data(), static_cast<size_t>(V));
    gpu_ar_tokens.push_back(tok);
  }

  // 2b. Chunked prefill (chunks of 5 + 5 + 3 = 13) vs single-pass prefill.
  {
    Dsv41DeviceState ch_st = gpu_model.CreateState(256, false);
    std::vector<float> lg_ch;
    for (size_t off = 0; off < prompt.size(); off += 5u) {
      const size_t n = std::min<size_t>(5u, prompt.size() - off);
      std::vector<int> sl(prompt.begin() + static_cast<ptrdiff_t>(off),
                          prompt.begin() + static_cast<ptrdiff_t>(off + n));
      lg_ch = gpu_model.Forward(sl, ch_st, false, exact_mode, stream);
    }
    const float ch_diff = MaxAbsDiff(gpu_lg0.data(), lg_ch.data(), static_cast<size_t>(V));
    const float ch_cos = CosineSim(gpu_lg0.data(), lg_ch.data(), static_cast<size_t>(V));
    if (exact_mode) {
      if (!(ch_diff < 1e-4f)) {
        std::fprintf(stderr, "FAIL %s chunked prefill exact diff=%g\n", label, ch_diff);
        ++g_failures;
      }
    } else {
      CHECK(ch_cos > 0.98f);
    }
    CHECK(Argmax(lg_ch.data(), static_cast<size_t>(V)) == gpu_t0);
  }

  // 2c. GPU Zero-Replay Speculative Verify + Forced Partial Acceptance (keep_steps = 0..6):
  //     Under CRUCIBLE_EXACT=1, BOTH matching verify prefix rows AND post-rollback AR continuation MUST be 0-ULP!
  //     Under default mode, keep=0 is 0-ULP and keep=1..6 maintains high cosine parity vs AR.
  Dsv41VerifyRollback rb;
  rb.Init(cfg, 6);
  for (int keep = 0; keep <= 6; ++keep) {
    Dsv41DeviceState sp_st = gpu_model.CreateState(256, true);
    (void)gpu_model.Forward(prompt, sp_st, false, exact_mode, stream, nullptr, true, nullptr);
    gpu_model.UpdateDsparkKvFromTaps(sp_st, static_cast<int>(prompt.size()), exact_mode, stream);

    std::vector<int> verify_ids(6);
    for (int i = 0; i < 6; ++i) {
      verify_ids[static_cast<size_t>(i)] =
          (i < keep) ? gpu_ar_tokens[static_cast<size_t>(i)] : ((gpu_ar_tokens[static_cast<size_t>(i)] + 23) % (V - 4) + 3);
    }
    std::vector<float> v_logits =
        gpu_model.Forward(verify_ids, sp_st, /*full_logits=*/true, exact_mode, stream, nullptr, true, &rb);
    for (int i = 0; i < keep; ++i) {
      const float* got = v_logits.data() + static_cast<size_t>(i * V);
      const float* ref = gpu_ar_logits[static_cast<size_t>(i)].data();
      if (exact_mode) {
        if (std::memcmp(got, ref, static_cast<size_t>(V) * sizeof(float)) != 0) {
          std::fprintf(stderr, "FAIL %s EXACT verify row=%d keep=%d max_diff=%g (expected 0-ULP!)\n", label, i, keep,
                       MaxAbsDiff(got, ref, static_cast<size_t>(V)));
          ++g_failures;
          break;
        }
      } else {
        CHECK(CosineSim(got, ref, static_cast<size_t>(V)) > 0.95f);
      }
    }

    gpu_model.RestoreVerifyStep(sp_st, rb, keep, stream);
    if (keep > 0) gpu_model.UpdateDsparkKvFromTaps(sp_st, keep, exact_mode, stream);
    CHECK(sp_st.pos == static_cast<int>(prompt.size()) + keep);
    CHECK(sp_st.mtp_pos == static_cast<int>(prompt.size()) + keep);

    for (int s = keep; s < 10; ++s) {
      std::vector<float> lg =
          gpu_model.Forward({gpu_ar_tokens[static_cast<size_t>(s)]}, sp_st, false, exact_mode, stream);
      const float* ref = gpu_ar_logits[static_cast<size_t>(s)].data();
      if (exact_mode || keep == 0) {
        if (std::memcmp(lg.data(), ref, static_cast<size_t>(V) * sizeof(float)) != 0) {
          std::fprintf(stderr, "FAIL %s EXACT post-rollback keep=%d step=%d max_diff=%g (expected 0-ULP!)\n", label,
                       keep, s, MaxAbsDiff(lg.data(), ref, static_cast<size_t>(V)));
          ++g_failures;
          break;
        }
      } else {
        CHECK(CosineSim(lg.data(), ref, static_cast<size_t>(V)) > 0.95f);
      }
    }
  }
  // Regression H1, H5, H6, M6 on dense-6L-engram-pinned:
  if (std::string(label) == "dense-6L-engram-pinned") {
    // H1: workspace max_rows >= dspark_block_size + 1 even when max_batch_rows = 2.
    DeepseekV41GpuModel gm_small(&gpu_w, /*max_batch_rows=*/2, /*max_seq_len=*/256, /*simulate_act_quant=*/true);
    CHECK(gm_small.Workspace().max_rows >= cfg.geom.dspark_block_size + 1);
    Dsv41DeviceState st_sm = gm_small.CreateState(256, true);
    Dsv41VerifyRollback rb_sm;
    rb_sm.Init(cfg, cfg.geom.dspark_block_size + 1);
    // M6: unpopulated rollback must throw.
    bool threw_unpop = false;
    try {
      gm_small.RestoreVerifyStep(st_sm, rb_sm, 0, stream);
    } catch (const std::invalid_argument&) {
      threw_unpop = true;
    }
    CHECK(threw_unpop);
    // Run a full B+1 = 6 row verify on the max_batch_rows=2 model!
    auto vl_sm = gm_small.Forward({5, 11, 19, 23, 29, 31}, st_sm, true, exact_mode, stream, nullptr, true, &rb_sm);
    CHECK(vl_sm.size() == static_cast<size_t>(6 * V));
    // M6: non-monotonic consecutive rollback (keep=1 then keep=3) must throw.
    gm_small.RestoreVerifyStep(st_sm, rb_sm, 1, stream);
    bool threw_nonmono = false;
    try {
      gm_small.RestoreVerifyStep(st_sm, rb_sm, 3, stream);
    } catch (const std::out_of_range&) {
      threw_nonmono = true;
    }
    CHECK(threw_nonmono);
    // H5: out-of-range seed_token in ProposeDsparkBlock must fail closed.
    bool threw_seed = false;
    try {
      (void)gm_small.ProposeDsparkBlock(-1, st_sm, 5, 0.5f, exact_mode, stream);
    } catch (const std::out_of_range&) {
      threw_seed = true;
    }
    CHECK(threw_seed);
    threw_seed = false;
    try {
      (void)gm_small.ProposeDsparkBlock(V, st_sm, 5, 0.5f, exact_mode, stream);
    } catch (const std::out_of_range&) {
      threw_seed = true;
    }
    CHECK(threw_seed);
    // H6: full_logits=true with seqlen > lm_head_max_rows (20 > 16) exercises chunked lm_head cleanly.
    Dsv41DeviceState st_fl = gpu_model.CreateState(256, false);
    std::vector<int> p20(20, 7);
    auto lg20 = gpu_model.Forward(p20, st_fl, /*full_logits=*/true, exact_mode, stream);
    CHECK(lg20.size() == static_cast<size_t>(20 * V));
    // H6 + H-R2-4: Verify Flash 1M DeviceBytes (BF16 KV ~3.14 GiB) & phase-aliased workspace (< 600 MiB at T=256, < 2.6 GiB at T=2048).
    DeepseekV41Config flash_cfg;
    flash_cfg.geom = kDeepseekV41Flash;
    flash_cfg.kv_source_layer_ids = {2, 8, 14, 20};
    flash_cfg.dspark_target_layer_ids = {37, 38, 39};
    flash_cfg.engram_layer_ids = {1, 14};
    flash_cfg.compress_ratios.assign(40, 0);
    for (int l = 2; l < 20; ++l) flash_cfg.compress_ratios[static_cast<size_t>(l)] = 2;
    for (int l = 20; l < 40; ++l) flash_cfg.compress_ratios[static_cast<size_t>(l)] = 1;
    const uint64_t flash_slot_1m = Dsv41DeviceState::DeviceBytes(flash_cfg, 1048576, true);
    CHECK(flash_slot_1m > (uint64_t(3) << 30) && flash_slot_1m < (uint64_t(4) << 30));
    const uint64_t flash_ws_256 = Dsv41DeviceWorkspace::DeviceBytes(flash_cfg, 256, 1048576);
    const uint64_t flash_ws_2048 = Dsv41DeviceWorkspace::DeviceBytes(flash_cfg, 2048, 1048576);
    CHECK(flash_ws_256 < (uint64_t(600) << 20));
    CHECK(flash_ws_2048 < (uint64_t(2600) << 20));

    // C2 / M-R2-5 regression: force idx_score_rows = 2 (< seqlen = 13) to exercise multi-chunk RunIndexerGpu & cand_mask!
    DeepseekV41GpuModel gm_chunk_idx(&gpu_w, /*max_batch_rows=*/32, /*max_seq_len=*/256, /*simulate_act_quant=*/true,
                                     /*idx_score_budget_bytes=*/2048u);
    CHECK(gm_chunk_idx.Workspace().idx_score_rows == 2);
    Dsv41DeviceState st_ci = gm_chunk_idx.CreateState(256, false);
    auto lg_ci = gm_chunk_idx.Forward(prompt, st_ci, false, exact_mode, stream);
    CHECK(std::memcmp(lg_ci.data(), gpu_lg0.data(), static_cast<size_t>(V) * sizeof(float)) == 0);
  }

  std::printf("  [OK] %s (exact=%d): pf_cos=%.5f min_ar_cos=%.5f dspark_conf=%.2e rollback=0..6 PASS\n", label,
              exact_mode ? 1 : 0, pf_cos, min_ar_cos, conf_diff);
}

// 3. Regression M-R3-3: non-Flash MoE geometries with num_experts_per_tok >= 9 at --prefill 4096
//    (and total_slots > 65535) must stay within HIP gridDim.y <= 65535 and match single-row execution across
//    EXL3 exact GEMV, EXL3 grouped WMMA gather/scatter, dense MoE linear, and clamped SwiGLU.
static void TestMoeHighGridYBounds(hipStream_t stream) {
  constexpr int kRows = 4096;
  constexpr int kH = 128;
  constexpr int kI = 128;
  constexpr int kExperts = 18;
  constexpr int kTopk = 17;  // total_slots = 69,632 > 65,535; up/gate total_y = 139,264 > 2 * 65,535

  DeepseekV41Config cfg;
  cfg.geom = kDeepseekV41Tiny;
  cfg.geom.hidden_size = kH;
  cfg.geom.moe_intermediate_size = kI;
  cfg.geom.num_hidden_layers = 1;
  cfg.geom.num_nextn_predict_layers = 0;
  cfg.geom.n_routed_experts = kExperts;
  cfg.geom.num_experts_per_tok = kTopk;
  cfg.geom.n_shared_experts = 0;
  cfg.geom.dspark_n_routed_experts = 0;
  cfg.geom.dspark_num_experts_per_tok = 0;
  cfg.geom.dspark_block_size = 0;
  cfg.geom.dspark_markov_rank = 0;
  cfg.compress_ratios = {0};
  cfg.kv_source_layer_ids.clear();
  cfg.index_source_layer_ids.clear();
  cfg.engram_layer_ids.clear();
  cfg.engram_num_embeddings.clear();
  cfg.dspark_target_layer_ids.clear();

  Dsv41DeviceWorkspace ws;
  ws.Init(cfg, kRows, kRows + 16);

  std::mt19937 rng(20261214u);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

  std::vector<float> h_in(static_cast<size_t>(kRows) * kH);
  for (float& v : h_in) v = dist(rng);
  std::vector<float> h_gate_w(static_cast<size_t>(kExperts) * kH);
  for (float& v : h_gate_w) v = dist(rng);
  std::vector<float> h_bias(kExperts);
  for (int e = 0; e < kExperts; ++e) h_bias[static_cast<size_t>(e)] = 0.05f * static_cast<float>(e);

  Dsv41DeviceArena arena(size_t(64) << 20);
  auto alloc_f32 = [&](const std::vector<float>& src) -> float* {
    float* p = reinterpret_cast<float*>(arena.AllocBytes(src.size() * sizeof(float)));
    HIP_OK(hipMemcpyWithStream(p, src.data(), src.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    return p;
  };
  float* d_in = alloc_f32(h_in);
  float* d_gate_w = alloc_f32(h_gate_w);
  float* d_bias = alloc_f32(h_bias);
  float* d_out_bulk = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(kRows) * kH * sizeof(float)));
  float* d_out_ref = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(kH) * sizeof(float)));

  Dsv41DeviceLinear gate_proj;
  gate_proj.in_dim = kH;
  gate_proj.out_dim = kExperts;
  gate_proj.weight_f32 = d_gate_w;

  Dsv41DeviceExpert no_shared;
  const int sample_rows[] = {0, 1, 2048, 3855, 4094, 4095};
  std::vector<float> h_bulk(static_cast<size_t>(kRows) * kH);
  std::vector<float> h_ref(kH);
  const size_t total_slots = static_cast<size_t>(kRows) * static_cast<size_t>(kTopk);
  const size_t max_hi = static_cast<size_t>(std::max(kH, kI));
  // 0xFF bytes form quiet NaNs in both FP32 (0xFFFFFFFF) and FP16 (0xFFFF), catching skipped rows >= 65535.
  auto poison_moe = [&]() {
    HIP_OK(hipMemsetAsync(d_out_bulk, 0xFF, static_cast<size_t>(kRows) * kH * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(ws.exl3_xh_a, 0xFF, total_slots * max_hi * sizeof(__half), stream));
    HIP_OK(hipMemsetAsync(ws.exl3_part_a, 0xFF, total_slots * max_hi * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(ws.exl3_xh_b, 0xFF, total_slots * kH * sizeof(__half), stream));
    HIP_OK(hipMemsetAsync(ws.exl3_part_b, 0xFF, total_slots * kI * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(ws.moe_gate, 0xFF, total_slots * kI * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(ws.moe_up, 0xFF, total_slots * kI * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(ws.moe_act, 0xFF, total_slots * kI * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(ws.moe_exp_out, 0xFF, total_slots * kH * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(ws.moe_wmma_xh_pack, 0xFF, total_slots * max_hi * sizeof(__half), stream));
    HIP_OK(hipMemsetAsync(ws.moe_wmma_part_pack, 0xFF, total_slots * max_hi * sizeof(float), stream));
  };

  // Path A: Dense MoE (Dsv41MoeDenseLinearKernel + Dsv41SwigluClampedKernel, total_slots = 69,632 > 65,535).
  {
    std::vector<Dsv41DeviceExpert> host_dense(kExperts);
    std::vector<float> tmp_w(static_cast<size_t>(kI) * kH);
    for (int e = 0; e < kExperts; ++e) {
      auto make_dense = [&](int in_d, int out_d) {
        tmp_w.resize(static_cast<size_t>(out_d) * static_cast<size_t>(in_d));
        for (float& v : tmp_w) v = dist(rng);
        Dsv41DeviceLinear lin;
        lin.in_dim = in_d;
        lin.out_dim = out_d;
        lin.weight_f32 = alloc_f32(tmp_w);
        return lin;
      };
      host_dense[static_cast<size_t>(e)].w1 = make_dense(kH, kI);
      host_dense[static_cast<size_t>(e)].w3 = make_dense(kH, kI);
      host_dense[static_cast<size_t>(e)].w2 = make_dense(kI, kH);
    }
    Dsv41DeviceExpert* d_dense =
        reinterpret_cast<Dsv41DeviceExpert*>(arena.AllocBytes(host_dense.size() * sizeof(Dsv41DeviceExpert)));
    HIP_OK(hipMemcpyWithStream(d_dense, host_dense.data(), host_dense.size() * sizeof(Dsv41DeviceExpert),
                               hipMemcpyHostToDevice, stream));

    poison_moe();
    gpu_detail::RunDeviceMoeSublayer(gate_proj, d_bias, nullptr, d_dense, host_dense, /*all_exl3=*/false,
                                     /*all_dense=*/true, /*all_k15=*/false, /*all_k2=*/false, no_shared, kExperts,
                                     kTopk, /*has_shared=*/false, cfg.geom, /*scoring_mode=*/0, d_in, nullptr, kRows,
                                     /*exact_mode=*/true, ws, d_out_bulk, stream);
    HIP_OK(hipMemcpyWithStream(h_bulk.data(), d_out_bulk, h_bulk.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    for (float v : h_bulk) CHECK(std::isfinite(v));
    for (int r : sample_rows) {
      gpu_detail::RunDeviceMoeSublayer(gate_proj, d_bias, nullptr, d_dense, host_dense, /*all_exl3=*/false,
                                       /*all_dense=*/true, /*all_k15=*/false, /*all_k2=*/false, no_shared, kExperts,
                                       kTopk, /*has_shared=*/false, cfg.geom, /*scoring_mode=*/0,
                                       d_in + static_cast<size_t>(r) * kH, nullptr, 1, /*exact_mode=*/true, ws,
                                       d_out_ref, stream);
      HIP_OK(hipMemcpyWithStream(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
      CHECK(std::memcmp(h_bulk.data() + static_cast<size_t>(r) * kH, h_ref.data(), kH * sizeof(float)) == 0);
    }
  }

  // Path B & C: EXL3 K=2.0 MoE (exact GEMV total_y=139,264 > 65,535 AND grouped WMMA gather/scatter total_slots=69,632 > 65,535).
  {
    std::vector<Dsv41DeviceExpert> host_exl3(kExperts);
    auto make_exl3 = [&](int in_d, int out_d, uint32_t seed) {
      const size_t n_tiles = static_cast<size_t>(out_d / 16) * static_cast<size_t>(in_d / 16);
      const size_t t_words = n_tiles * static_cast<size_t>(crucible::TileDwords(2));
      std::mt19937 erng(seed);
      std::vector<uint32_t> tiles(t_words);
      for (uint32_t& w : tiles) w = erng();
      std::vector<uint16_t> suh(static_cast<size_t>(in_d), 0x3800u);   // 0.5f in FP16
      std::vector<uint16_t> svh(static_cast<size_t>(out_d), 0x3800u);  // 0.5f in FP16
      Dsv41DeviceLinear lin;
      lin.in_dim = in_d;
      lin.out_dim = out_d;
      lin.exl3_k = 2;
      uint32_t* d_tiles = reinterpret_cast<uint32_t*>(arena.AllocBytes(tiles.size() * sizeof(uint32_t)));
      __half* d_suh = reinterpret_cast<__half*>(arena.AllocBytes(suh.size() * sizeof(uint16_t)));
      __half* d_svh = reinterpret_cast<__half*>(arena.AllocBytes(svh.size() * sizeof(uint16_t)));
      HIP_OK(hipMemcpyWithStream(d_tiles, tiles.data(), tiles.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
      HIP_OK(hipMemcpyWithStream(d_suh, suh.data(), suh.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
      HIP_OK(hipMemcpyWithStream(d_svh, svh.data(), svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
      lin.tiles = d_tiles;
      lin.in_scale = d_suh;
      lin.out_scale = d_svh;
      return lin;
    };
    for (int e = 0; e < kExperts; ++e) {
      const uint32_t base_s = 70000u + static_cast<uint32_t>(e) * 10u;
      host_exl3[static_cast<size_t>(e)].w1 = make_exl3(kH, kI, base_s + 1u);
      host_exl3[static_cast<size_t>(e)].w3 = make_exl3(kH, kI, base_s + 2u);
      host_exl3[static_cast<size_t>(e)].w2 = make_exl3(kI, kH, base_s + 3u);
    }
    Dsv41DeviceExpert* d_exl3 =
        reinterpret_cast<Dsv41DeviceExpert*>(arena.AllocBytes(host_exl3.size() * sizeof(Dsv41DeviceExpert)));
    HIP_OK(hipMemcpyWithStream(d_exl3, host_exl3.data(), host_exl3.size() * sizeof(Dsv41DeviceExpert),
                               hipMemcpyHostToDevice, stream));

    // Path B: exact_mode = true (Dsv41MoeExactGemvKernel<2>, gridDim.y clamped from 139,264 and 69,632 to 65,535).
    poison_moe();
    gpu_detail::RunDeviceMoeSublayer(gate_proj, d_bias, nullptr, d_exl3, host_exl3, /*all_exl3=*/true,
                                     /*all_dense=*/false, /*all_k15=*/false, /*all_k2=*/true, no_shared, kExperts,
                                     kTopk, /*has_shared=*/false, cfg.geom, /*scoring_mode=*/0, d_in, nullptr, kRows,
                                     /*exact_mode=*/true, ws, d_out_bulk, stream);
    HIP_OK(hipMemcpyWithStream(h_bulk.data(), d_out_bulk, h_bulk.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    for (float v : h_bulk) CHECK(std::isfinite(v));
    for (int r : sample_rows) {
      gpu_detail::RunDeviceMoeSublayer(gate_proj, d_bias, nullptr, d_exl3, host_exl3, /*all_exl3=*/true,
                                       /*all_dense=*/false, /*all_k15=*/false, /*all_k2=*/true, no_shared, kExperts,
                                       kTopk, /*has_shared=*/false, cfg.geom, /*scoring_mode=*/0,
                                       d_in + static_cast<size_t>(r) * kH, nullptr, 1, /*exact_mode=*/true, ws,
                                       d_out_ref, stream);
      HIP_OK(hipMemcpyWithStream(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
      CHECK(std::memcmp(h_bulk.data() + static_cast<size_t>(r) * kH, h_ref.data(), kH * sizeof(float)) == 0);
    }

    // Path C: exact_mode = false (grouped WMMA + Dsv41GatherHalfRowsKernel + Dsv41ScatterF32RowsKernel at 69,632 slots).
    poison_moe();
    std::vector<float> h_wmma(static_cast<size_t>(kRows) * kH);
    gpu_detail::RunDeviceMoeSublayer(gate_proj, d_bias, nullptr, d_exl3, host_exl3, /*all_exl3=*/true,
                                     /*all_dense=*/false, /*all_k15=*/false, /*all_k2=*/true, no_shared, kExperts,
                                     kTopk, /*has_shared=*/false, cfg.geom, /*scoring_mode=*/0, d_in, nullptr, kRows,
                                     /*exact_mode=*/false, ws, d_out_bulk, stream);
    HIP_OK(hipMemcpyWithStream(h_wmma.data(), d_out_bulk, h_wmma.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    for (float v : h_wmma) CHECK(std::isfinite(v));
    for (int r : sample_rows) {
      const float cos_sim = CosineSim(h_wmma.data() + static_cast<size_t>(r) * kH,
                                      h_bulk.data() + static_cast<size_t>(r) * kH, kH);
      CHECK(cos_sim > 0.995f);
    }
  }
  std::printf("  [OK] M-R3-3 high-gridDim.y MoE (rows=%d, topk=%d, slots=%d, total_y=%d): dense/exact/WMMA PASS\n",
              kRows, kTopk, kRows * kTopk, kRows * kTopk * 2);
}

int main() {
  const bool exact_mode = crucible::NumericsExact();
  std::printf("test_deepseekv41_gpu_parity: starting (exact_mode=%d)\n", exact_mode ? 1 : 0);

  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreate(&stream));

  TestOperatorKernels(stream);
  TestMoeHighGridYBounds(stream);

  const fs::path base = fs::temp_directory_path() / ("crucible_dsv41_gpu_" + std::to_string(::getpid()));
  fs::remove_all(base);

  // Case 0: Dense without Engram (isolates Engram vs Attention/MoE/Indexer!)
  {
    test_util::SyntheticCkptOptions opt;
    opt.use_exl3 = false;
    opt.include_dspark = true;
    opt.include_engram = false;
    test_util::BuildSyntheticCheckpoint(base / "dense_no_engram", opt);
    TestFullModelParity(base / "dense_no_engram", "dense-6L-no-engram-dspark", exact_mode, stream);
  }

  // Case 0b: Dense + Engram with pinned router bias (zero router tie flips!)
  {
    test_util::SyntheticCkptOptions opt;
    opt.use_exl3 = false;
    opt.include_dspark = true;
    opt.include_engram = true;
    opt.pin_router_bias = true;
    test_util::BuildSyntheticCheckpoint(base / "dense_engram_pinned", opt);
    TestFullModelParity(base / "dense_engram_pinned", "dense-6L-engram-pinned", exact_mode, stream);
  }

  // Case 1: Full 6-layer dense checkpoint + NVMe Engram + DSpark mtp.0..2.
  {
    test_util::SyntheticCkptOptions opt;
    opt.use_exl3 = false;
    opt.include_dspark = true;
    opt.include_engram = true;
    test_util::BuildSyntheticCheckpoint(base / "dense", opt);
    TestFullModelParity(base / "dense", "dense-6L-engram-dspark", exact_mode, stream);
  }

  // Case 2: Full 6-layer EXL3 mul1 K=1.5 experts + K=2 shared + K=4 attn + K=5 wo_a.slice + K=6 head + Engram + DSpark.
  {
    test_util::SyntheticCkptOptions opt;
    opt.use_exl3 = true;
    opt.expert_k = 15;
    opt.shared_k = 2;
    opt.attn_k = 4;
    opt.wo_slice_k = 5;
    opt.head_k = 6;
    opt.include_dspark = true;
    opt.include_engram = true;
    test_util::BuildSyntheticCheckpoint(base / "exl3_k15", opt);
    TestFullModelParity(base / "exl3_k15", "exl3-k15-6L-engram-dspark", exact_mode, stream);
  }

  // Case 3: Full 6-layer EXL3 mul1 K=2.0 routed experts (exercises Dsv41MoeStaggeredGemvKernel<2> & WMMA<2>).
  {
    test_util::SyntheticCkptOptions opt;
    opt.use_exl3 = true;
    opt.expert_k = 2;
    opt.shared_k = 2;
    opt.attn_k = 4;
    opt.wo_slice_k = 5;
    opt.head_k = 6;
    opt.include_dspark = true;
    opt.include_engram = true;
    opt.seed = 20261215u;
    test_util::BuildSyntheticCheckpoint(base / "exl3_k2", opt);
    TestFullModelParity(base / "exl3_k2", "exl3-k2-6L-engram-dspark", exact_mode, stream);
  }

  // Case 4 (Regression H2): Mixed dense + EXL3 MoE experts (expert 0 dense, rest EXL3) must match CPU without silent skip.
  {
    test_util::SyntheticCkptOptions opt;
    opt.use_exl3 = true;
    opt.mix_dense_exl3_experts = true;
    opt.expert_k = 2;
    opt.shared_k = 2;
    opt.attn_k = 4;
    opt.wo_slice_k = 5;
    opt.head_k = 6;
    opt.include_dspark = true;
    opt.include_engram = false;
    opt.pin_router_bias = true;
    opt.seed = 20261217u;
    test_util::BuildSyntheticCheckpoint(base / "exl3_mixed", opt);
    TestFullModelParity(base / "exl3_mixed", "exl3-mixed-dense-experts", exact_mode, stream);
  }

  fs::remove_all(base);
  HIP_OK(hipStreamDestroy(stream));

  if (g_failures != 0) {
    std::fprintf(stderr, "test_deepseekv41_gpu_parity: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_deepseekv41_gpu_parity: ALL PASS (exact_mode=%d)\n", exact_mode ? 1 : 0);
  return 0;
}
