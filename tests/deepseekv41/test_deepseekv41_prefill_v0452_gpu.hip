// Offline-built gfx1151 GPU parity binary for the v0.45.2 DeepSeek-V4.1 prefill sprint
// (test_deepseekv41_prefill_v0452_gpu). Each case runs the new path and the reference path on the same device
// inputs and compares the bits (memcmp) unless the case states an explicit bound.
// Run it in both modes: default (packed prefill paths) and CRUCIBLE_EXACT=1 (exact GEMV invariance).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../../engine/layers/numerics.h"
#include "../../engine/model/deepseekv41/cpu_ref.h"
#include "../../engine/model/deepseekv41/gpu_model.h"
#include "../../engine/model/deepseekv41/gpu_weights.h"
#include "synthetic_ckpt.h"
#include "v0452_hc_fused_cases.h"

#include <hip/hip_runtime.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::deepseekv41;

namespace crucible::deepseekv41 {
// Forward vision TU linear calls to this standalone test's gpu_model.h dispatch without linking deepseekv41_kernels_tu.
void RunDsv41DeviceLinearTu(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_bf16, bool exact_mode,
                            __half* xh_scratch, float* part_scratch, float* dst, hipStream_t stream, size_t part_cap) {
  gpu_detail::RunDeviceLinear(lin, src, rows, round_bf16, exact_mode, xh_scratch, part_scratch, dst, stream, part_cap);
}
}  // namespace crucible::deepseekv41

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

namespace {

struct SyntheticExl3 {
  std::vector<uint32_t> trellis;
  std::vector<__half> in_scale;
  std::vector<__half> out_scale;
};

// Random trellis words decode to valid codebook values for every K, so random bits are a full-coverage input.
SyntheticExl3 MakeExl3(int in_dim, int out_dim, int k, std::mt19937& rng) {
  std::uniform_real_distribution<float> scale(-0.25f, 0.25f);
  SyntheticExl3 w;
  w.trellis.resize(static_cast<size_t>(in_dim / 16) * (out_dim / 16) * crucible::TileDwords(k));
  for (auto& v : w.trellis) v = rng();
  w.in_scale.resize(in_dim);
  w.out_scale.resize(out_dim);
  for (auto& v : w.in_scale) v = __float2half(scale(rng));
  for (auto& v : w.out_scale) v = __float2half(scale(rng));
  return w;
}

Dsv41DeviceLinear UploadExl3(Dsv41DeviceArena& arena, const SyntheticExl3& w, int in_dim, int out_dim, int k) {
  Dsv41DeviceLinear lin;
  lin.in_dim = in_dim;
  lin.out_dim = out_dim;
  lin.exl3_k = k;
  lin.tiles = arena.UploadVector(w.trellis);
  lin.in_scale = arena.UploadVector(w.in_scale);
  lin.out_scale = arena.UploadVector(w.out_scale);
  return lin;
}

bool SameBits(const float* a, const float* b, size_t n, hipStream_t stream) {
  std::vector<float> ha(n), hb(n);
  HIP_OK(hipMemcpyAsync(ha.data(), a, n * sizeof(float), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipMemcpyAsync(hb.data(), b, n * sizeof(float), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  return std::memcmp(ha.data(), hb.data(), n * sizeof(float)) == 0;
}

// The unpacked 32x64 path that K=6 projections took before v0.45.2: input transform, WMMA GEMM, output transform.
void UnpackedReference(const Dsv41DeviceLinear& lin, const float* x, int rows, bool round, __half* xh, float* part,
                       float* dst, hipStream_t stream) {
  const int in_blks = rows * (lin.in_dim / 128);
  hipLaunchKernelGGL(Dsv41Exl3InTransformKernel, dim3((in_blks + 7) / 8), dim3(256), 0, stream, x, lin.in_scale,
                     rows, lin.in_dim, xh);
  const dim3 grid(lin.out_dim / 64, (rows + 31) / 32);
  if (lin.exl3_k == 6) {
    hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<6>, grid, dim3(128), 0, stream, lin.tiles, xh, lin.in_dim,
                       lin.out_dim, rows, part);
  } else {
    hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<5>, grid, dim3(128), 0, stream, lin.tiles, xh, lin.in_dim,
                       lin.out_dim, rows, part);
  }
  const int out_blks = rows * (lin.out_dim / 128);
  hipLaunchKernelGGL(Dsv41Exl3OutTransformKernel, dim3((out_blks + 7) / 8), dim3(256), 0, stream, part,
                     lin.out_scale, rows, lin.out_dim, 1, round ? 1 : 0, dst);
  gpu_detail::CheckLaunch("UnpackedReference");
}

// P0: the packed 128-row projection is bitwise equal to the unpacked path for K=5 and K=6, through both the
// direct launcher and the RunDeviceLinear dispatch (which must select it for K=6 at >= 64 rows).
void TestPackedDenseWidths(hipStream_t stream) {
  struct Shape { int in_dim, out_dim; };
  constexpr auto g = kDeepseekV41Flash;
  const Shape shapes[] = {{256, 1024}, {g.hidden_size, g.q_lora_rank}, {g.q_lora_rank, 2 * g.head_dim}};
  std::mt19937 rng(452);
  std::uniform_real_distribution<float> act(-2.0f, 2.0f);
  for (const auto& s : shapes) {
    const int max_rows = s.in_dim >= 1024 ? 2048 : 300;
    std::vector<float> x(static_cast<size_t>(max_rows) * s.in_dim);
    for (auto& v : x) v = act(rng);
    for (int k : {5, 6}) {
      const auto w = MakeExl3(s.in_dim, s.out_dim, k, rng);
      Dsv41DeviceArena arena((64u << 20) + static_cast<size_t>(max_rows) * (s.in_dim * 6u + s.out_dim * 12u));
      const auto lin = UploadExl3(arena, w, s.in_dim, s.out_dim, k);
      auto* input = arena.UploadVector(x);
      auto* xh = reinterpret_cast<__half*>(arena.AllocBytes(static_cast<size_t>(max_rows) * s.in_dim * 2));
      auto* part = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(max_rows) * s.out_dim * 4));
      auto* expected = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(max_rows) * s.out_dim * 4));
      auto* actual = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(max_rows) * s.out_dim * 4));
      for (int rows : {16, 63, 64, 129, max_rows}) {
        for (bool round : {false, true}) {
          UnpackedReference(lin, input, rows, round, xh, part, expected, stream);
          HIP_OK(hipMemsetAsync(actual, 0xFF, static_cast<size_t>(rows) * s.out_dim * 4, stream));
          if (rows >= kDsv41PackedMinRows) {
            gpu_detail::RunDeviceLinear(lin, input, rows, round, false, xh, part, actual, stream, 0);
          } else {
            gpu_detail::RunPackedDense(lin, nullptr, 1, input, rows, round, xh, actual, stream);
          }
          const bool same = SameBits(expected, actual, static_cast<size_t>(rows) * s.out_dim, stream);
          if (!same) std::fprintf(stderr, "  packed K=%d I=%d O=%d rows=%d round=%d differs\n", k, s.in_dim,
                                  s.out_dim, rows, round ? 1 : 0);
          CHECK(same);
        }
      }
    }
  }
}

// P0: grouped wo_a (8 groups, FP8 activation quant fused into the pack) at K=6 is bitwise equal to the
// separate quant + batched unpacked GEMM path that 1214 used before v0.45.2.
void TestPackedWoAK6(hipStream_t stream) {
  constexpr auto g = kDeepseekV41Flash;
  const int grp_in = g.OGroupInDim(), groups = g.o_groups, rank = g.o_lora_rank;
  const size_t width = static_cast<size_t>(groups) * grp_in;
  std::mt19937 rng(4520);
  std::normal_distribution<float> act(0.0f, 1.5f);
  for (int k : {5, 6}) {
    for (int rows : {64, 131}) {
      std::vector<float> x(static_cast<size_t>(rows) * width);
      for (auto& v : x) v = act(rng);
      Dsv41DeviceArena arena((256u << 20) + x.size() * 16u);
      std::vector<Dsv41DeviceLinear> host_groups;
      for (int i = 0; i < groups; ++i) host_groups.push_back(UploadExl3(arena, MakeExl3(grp_in, rank, k, rng), grp_in, rank, k));
      auto* d_groups = arena.UploadVector(host_groups);
      auto* src_ref = arena.UploadVector(x);
      auto* src_new = arena.UploadVector(x);
      auto* q_alias = reinterpret_cast<float*>(arena.AllocBytes(x.size() * sizeof(float)));
      const size_t part_cap = static_cast<size_t>(groups) * rows * rank;
      auto* part = reinterpret_cast<float*>(arena.AllocBytes(part_cap * sizeof(float)));
      auto* expected = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(rows) * groups * rank * 4));
      auto* actual = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(rows) * groups * rank * 4));
      const int blocks = rows * static_cast<int>(width / 32);
      hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3((blocks + 7) / 8), dim3(256), 0, stream, src_ref, blocks);
      auto* xh = reinterpret_cast<__half*>(q_alias);
      const int in_blks = groups * rows * (grp_in >> 7);
      hipLaunchKernelGGL(Dsv41WoABatchedInTransformKernel, dim3((in_blks + 7) / 8), dim3(256), 0, stream, d_groups,
                         src_ref, rows, groups, grp_in, xh);
      const dim3 g_wmma((rank + 63) / 64, (rows + 31) / 32, groups);
      if (k == 6) {
        hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<6>, g_wmma, dim3(128), 0, stream, d_groups, xh, rows,
                           groups, grp_in, rank, part);
      } else {
        hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<5>, g_wmma, dim3(128), 0, stream, d_groups, xh, rows,
                           groups, grp_in, rank, part);
      }
      const int out_blks = groups * rows * (rank >> 7);
      hipLaunchKernelGGL(Dsv41WoABatchedOutTransformKernel, dim3((out_blks + 7) / 8), dim3(256), 0, stream, d_groups,
                         part, rows, groups, rank, 1, 1, expected);
      gpu_detail::CheckLaunch("WoAReference");
      gpu_detail::RunWoAGroupsGpu(host_groups, d_groups, k, g, rows, false, src_new, q_alias, part, part_cap, actual,
                                  stream, /*quantize=*/true);
      const bool same = SameBits(expected, actual, static_cast<size_t>(rows) * groups * rank, stream);
      if (!same) std::fprintf(stderr, "  packed wo_a K=%d rows=%d differs\n", k, rows);
      CHECK(same);
    }
  }
}

// CRUCIBLE_EXACT=1: a K=6 projection at prefill width stays on the row-invariant GEMV order (no packed path).
void TestExactModeKeepsGemv(hipStream_t stream) {
  constexpr int in_dim = 512, out_dim = 1024, rows = 128;
  std::mt19937 rng(4521);
  std::uniform_real_distribution<float> act(-1.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(rows) * in_dim);
  for (auto& v : x) v = act(rng);
  Dsv41DeviceArena arena(32u << 20);
  const auto lin = UploadExl3(arena, MakeExl3(in_dim, out_dim, 6, rng), in_dim, out_dim, 6);
  auto* input = arena.UploadVector(x);
  auto* xh = reinterpret_cast<__half*>(arena.AllocBytes(rows * in_dim * 2));
  auto* part = reinterpret_cast<float*>(arena.AllocBytes(rows * out_dim * 4));
  auto* expected = reinterpret_cast<float*>(arena.AllocBytes(rows * out_dim * 4));
  auto* actual = reinterpret_cast<float*>(arena.AllocBytes(rows * out_dim * 4));
  hipLaunchKernelGGL(Dsv41Exl3InTransformKernel, dim3((rows * (in_dim / 128) + 7) / 8), dim3(256), 0, stream, input,
                     lin.in_scale, rows, in_dim, xh);
  hipLaunchKernelGGL(Dsv41Exl3GemvKernel<6>, dim3(out_dim / 128, rows), dim3(256), 0, stream, lin.tiles, xh, in_dim,
                     out_dim, part);
  hipLaunchKernelGGL(Dsv41Exl3OutTransformKernel, dim3((rows * (out_dim / 128) + 7) / 8), dim3(256), 0, stream, part,
                     lin.out_scale, rows, out_dim, 1, 1, expected);
  gpu_detail::CheckLaunch("ExactReference");
  gpu_detail::RunDeviceLinear(lin, input, rows, true, true, xh, part, actual, stream, 0);
  CHECK(SameBits(expected, actual, static_cast<size_t>(rows) * out_dim, stream));
}

int ArgmaxOf(const std::vector<float>& x) {
  int best = 0;
  for (int i = 1; i < static_cast<int>(x.size()); ++i) best = x[i] > x[best] ? i : best;
  return best;
}

double Cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return -2.0;
    dot += double(a[i]) * b[i];
    na += double(a[i]) * a[i];
    nb += double(b[i]) * b[i];
  }
  return na > 0 && nb > 0 ? dot / std::sqrt(na * nb) : -2.0;
}

// P0 integration: a 1214-style synthetic checkpoint (K=6 attention, wo_a slices and shared expert) prefilled in
// one 96-row chunk sends every K=6 dense projection through the packed kernel and its scratch aliases (the
// dead query buffer holds the packed wo_a input). GPU logits must track the host reference as the 13-token
// cases of test_deepseekv41_gpu_parity do, and two fresh states must agree bit for bit.
void TestLongPrefill1214(bool exact_mode, hipStream_t stream) {
  const fs::path dir = fs::temp_directory_path() / ("crucible_dsv41_v0452_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  test_util::SyntheticCkptOptions opt;
  opt.use_exl3 = opt.include_dspark = opt.include_engram = opt.flash_1214 = true;
  opt.split_engram = true;
  opt.attn_k = opt.wo_slice_k = opt.shared_k = 6;
  opt.pin_router_bias = true;
  test_util::BuildSyntheticCheckpoint(dir, opt);
  {
    const DeepseekV41Config cfg = LoadDeepseekV41Config(dir.string());
    DeepseekV41HostWeights hw = LoadDeepseekV41HostCheckpoint(dir.string());
    Dsv41DeviceWeights gpu_w = LoadDeepseekV41GpuWeights(dir.string(), /*load_dspark=*/false);
    DeepseekV41CpuModel cpu(std::move(hw), 256);
    DeepseekV41GpuModel gpu(&gpu_w, /*max_batch_rows=*/128, /*max_seq_len=*/256, /*simulate_act_quant=*/true);
    std::vector<int> prompt(96);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 5 + static_cast<int>((i * 37) % 240);
    DeepseekV41CpuState cs = cpu.CreateState();
    Dsv41DeviceState gs = gpu.CreateState(256, false);
    Dsv41DeviceState gs2 = gpu.CreateState(256, false);
    const auto cl = cpu.Forward(prompt, cs, false);
    const auto gl = gpu.Forward(prompt, gs, false, exact_mode, stream);
    const auto gl2 = gpu.Forward(prompt, gs2, false, exact_mode, stream);
    CHECK(static_cast<int>(gl.size()) == cfg.geom.vocab_size);
    CHECK(gl.size() == gl2.size() && std::memcmp(gl.data(), gl2.data(), gl.size() * sizeof(float)) == 0);
    // P1 strip-chunked PHASE_ATTN parity: force 3 strips of 32 rows (on 96-row prefill) and require 0-ULP memcmp == 0!
    Dsv41DeviceState gs_strip = gpu.CreateState(256, false);
    const int saved_strip = gpu.Workspace().attn_strip_rows;
    gpu.Workspace().attn_strip_rows = 32;
    const auto gl_strip = gpu.Forward(prompt, gs_strip, false, exact_mode, stream);
    gpu.Workspace().attn_strip_rows = saved_strip;
    CHECK(gl_strip.size() == gl.size() &&
          std::memcmp(gl_strip.data(), gl.data(), gl.size() * sizeof(float)) == 0);
    const double cos = Cosine(cl, gl);
    std::printf("  1214 96-row prefill: cos=%.6f cpu_tok=%d gpu_tok=%d strip32_eq=%d\n", cos, ArgmaxOf(cl),
                ArgmaxOf(gl), std::memcmp(gl_strip.data(), gl.data(), gl.size() * sizeof(float)) == 0 ? 1 : 0);
    CHECK(cos > 0.94);
    CHECK(ArgmaxOf(cl) == ArgmaxOf(gl));
  }
  fs::remove_all(dir);
}

// P2a: WMMA prefill router logits match Dsv41RouterTileKernel within < 1e-5 relative error (10x tighter than 1e-4)
// across typical RMS-normalized rows, outliers, overflow/tiny rescale tiles, and non-multiple-of-32 row tails.
void TestRouterWmma(hipStream_t stream) {
  constexpr int H = 5120, E = 384;
  std::mt19937 rng(45202u);
  std::normal_distribution<float> wn(0.0f, 0.03f);
  std::normal_distribution<float> xn(0.0f, 1.0f);
  std::vector<__half> h_w(static_cast<size_t>(E) * H);
  for (auto& v : h_w) v = __float2half(wn(rng));
  Dsv41DeviceArena arena(192u << 20);
  auto* d_w = arena.UploadVector(h_w);
  for (int rows : {64, 67, 129, 300, 4096}) {
    std::vector<float> h_x(static_cast<size_t>(rows) * H);
    for (int r = 0; r < rows; ++r) {
      float* row = h_x.data() + static_cast<size_t>(r) * H;
      if (r == 1) {
        // Trigger high-magnitude rescale pass (> 1023.5).
        for (int k = 0; k < H; ++k) row[k] = xn(rng) * 3000.0f;
      } else if (r == 2) {
        // Trigger low-magnitude rescale pass (< 0.0625).
        for (int k = 0; k < H; ++k) row[k] = xn(rng) * 1e-5f;
      } else if (r == 3) {
        std::fill(row, row + H, 0.0f);
      } else {
        for (int k = 0; k < H; ++k) row[k] = xn(rng);
      }
    }
    Dsv41DeviceArena case_arena(static_cast<size_t>(rows) * (H * 4u + E * 8u) + (4u << 20));
    auto* d_x = case_arena.UploadVector(h_x);
    auto* d_ref = reinterpret_cast<float*>(case_arena.AllocBytes(static_cast<size_t>(rows) * E * sizeof(float)));
    auto* d_wmma = reinterpret_cast<float*>(case_arena.AllocBytes(static_cast<size_t>(rows) * E * sizeof(float)));
    HIP_OK(hipMemsetAsync(d_wmma, 0xFF, static_cast<size_t>(rows) * E * sizeof(float), stream));
    gpu_detail::RunRouterPrefill(d_x, d_w, rows, H, E, d_ref, stream);
    RunRouterPrefillWmma(d_x, d_w, rows, H, E, d_wmma, stream);
    std::vector<float> h_ref(static_cast<size_t>(rows) * E), h_wmma(static_cast<size_t>(rows) * E);
    HIP_OK(hipMemcpyAsync(h_ref.data(), d_ref, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_wmma.data(), d_wmma, h_wmma.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    double max_rel = 0.0;
    bool zero_ok = true;
    for (int r = 0; r < rows; ++r) {
      double rmax = 0.0, rerr = 0.0;
      for (int c = 0; c < E; ++c) {
        const size_t idx = static_cast<size_t>(r) * E + c;
        CHECK(std::isfinite(h_wmma[idx]));
        if (r == 3 && h_wmma[idx] != 0.0f) zero_ok = false;
        rmax = std::max(rmax, std::fabs(static_cast<double>(h_ref[idx])));
        rerr = std::max(rerr, std::fabs(static_cast<double>(h_wmma[idx]) - static_cast<double>(h_ref[idx])));
      }
      if (rmax > 0.0) max_rel = std::max(max_rel, rerr / rmax);
    }
    std::printf("  router_wmma rows=%d: max_rel=%.3e zero_ok=%d\n", rows, max_rel, zero_ok ? 1 : 0);
    CHECK(zero_ok);
    CHECK(max_rel < 1e-5);
  }
}

}  // namespace

int main() {
  const bool exact_mode = crucible::NumericsExact();
  std::printf("test_deepseekv41_prefill_v0452_gpu: starting (exact_mode=%d)\n", exact_mode ? 1 : 0);
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreate(&stream));
  TestExactModeKeepsGemv(stream);
  TestPackedDenseWidths(stream);
  TestPackedWoAK6(stream);
  TestRouterWmma(stream);
  RunV0452HcFusedCases(stream, g_failures);
  TestLongPrefill1214(exact_mode, stream);
  HIP_OK(hipStreamSynchronize(stream));
  HIP_OK(hipStreamDestroy(stream));
  if (g_failures != 0) {
    std::fprintf(stderr, "test_deepseekv41_prefill_v0452_gpu: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_deepseekv41_prefill_v0452_gpu: ALL PASS (exact_mode=%d)\n", exact_mode ? 1 : 0);
  return 0;
}
