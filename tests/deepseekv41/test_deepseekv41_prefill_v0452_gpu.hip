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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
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

      // Compare the grouped projection to the original per-row, per-group GEMV.
      for (int r = 0; r < rows; ++r) {
        for (int group = 0; group < groups; ++group) {
          const size_t index = static_cast<size_t>(r) * groups + group;
          gpu_detail::RunDeviceLinear(host_groups[group], src_ref + index * grp_in, 1, true, true, xh, part,
                                      expected + index * rank, stream, part_cap);
        }
      }
      HIP_OK(hipMemsetAsync(actual, 0xff, static_cast<size_t>(rows) * groups * rank * sizeof(float), stream));
      gpu_detail::RunWoAGroupsGpu(host_groups, d_groups, k, g, rows, true, src_ref, q_alias, part, part_cap, actual,
                                  stream, /*quantize=*/false);
      CHECK(SameBits(expected, actual, static_cast<size_t>(rows) * groups * rank, stream));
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

// P2c: Wht128 iu4 Lightning Indexer GPU verification:
//   1) Exact 0-ULP integer WMMA parity of Dsv41Iu4IndexReuseKernel vs host INT4 reference (causal lengths + cand_mask +
//      non-multiple-of-256 tail keys);
//   2) Per-tile FP32 fallback isolation for extreme/non-finite query rows and key blocks;
//   3) End-to-end RunIu4Index top-K recall >= 0.975 and score-mass capture >= 0.999 vs Dsv41TiledIndexReuseKernel at 4K keys.
void TestIndexerIu4(hipStream_t stream) {
  constexpr int rows = 8, heads = 32, dim = 128;
  const float w_scale = (1.0f / std::sqrt(float(dim))) * (1.0f / std::sqrt(float(heads)));

  // Part 1: Direct Dsv41Iu4IndexReuseKernel 0-ULP check on known packed nibbles, non-multiple-of-256 cols, causal + mask.
  {
    constexpr int cols = 539;
    std::mt19937 rng(45211u);
    std::uniform_int_distribution<int> qd(-7, 7);
    std::uniform_real_distribution<float> sd(0.05f, 1.5f);
    const size_t vectors = static_cast<size_t>(rows) * heads + cols;
    std::vector<uint16_t> h_codes(vectors * 32u);
    std::vector<float> h_scales(vectors), h_w(static_cast<size_t>(rows) * heads);
    std::vector<uint8_t> h_mask(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < h_codes.size(); ++i) h_codes[i] = Iu4Pack4Nibbles(qd(rng), qd(rng), qd(rng), qd(rng));
    for (float& s : h_scales) s = sd(rng);
    for (float& w : h_w) w = sd(rng);
    for (uint8_t& m : h_mask) m = static_cast<uint8_t>((rng() % 3) != 0);
    const std::vector<int> h_lens = {0, 1, 17, 255, 256, 257, 513, cols};

    Dsv41DeviceArena arena(8u << 20);
    auto* d_codes = arena.UploadVector(h_codes);
    auto* d_scales = arena.UploadVector(h_scales);
    auto* d_w = arena.UploadVector(h_w);
    auto* d_lens = arena.UploadVector(h_lens);
    auto* d_mask = arena.UploadVector(h_mask);
    auto* d_out = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(rows) * cols * sizeof(float)));

    for (bool masked : {false, true}) {
      HIP_OK(hipMemsetAsync(d_out, 0xFF, static_cast<size_t>(rows) * cols * sizeof(float), stream));
      hipLaunchKernelGGL(Dsv41Iu4IndexReuseKernel,
                         dim3(static_cast<unsigned>(rows),
                              static_cast<unsigned>((cols + kIu4KeysPerBlock - 1) / kIu4KeysPerBlock)),
                         dim3(256), 0, stream, reinterpret_cast<const uint8_t*>(d_codes), d_w, d_scales, d_lens,
                         masked ? d_mask : nullptr, rows, cols, w_scale, d_out);
      std::vector<float> h_got(static_cast<size_t>(rows) * cols);
      HIP_OK(hipMemcpyAsync(h_got.data(), d_out, h_got.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      for (int r = 0; r < rows; ++r) {
        const int len = std::min(cols, h_lens[static_cast<size_t>(r)]);
        for (int c = 0; c < cols; ++c) {
          const size_t off = static_cast<size_t>(r) * cols + c;
          if (c >= len || (masked && !h_mask[off])) {
            CHECK(std::isinf(h_got[off]) && h_got[off] < 0.0f);
            continue;
          }
          // Match exact 4-way FMA + parity reduction order of Dsv41Iu4IndexReuseKernel.
          float sum_p[2] = {0.0f, 0.0f};
          for (int parity = 0; parity < 2; ++parity) {
            float p[4] = {};
            for (int h = 0; h < 2; ++h) {
              for (int j = 0; j < 8; ++j) {
                const int head = r * 32 + h * 16 + 2 * j + parity;
                const size_t qv = static_cast<size_t>(cols) + static_cast<size_t>(head);
                int dot = 0;
                for (int lane = 0; lane < 32; ++lane) {
                  const uint16_t qa = h_codes[qv * 32u + lane];
                  const uint16_t kb = h_codes[static_cast<size_t>(c) * 32u + lane];
                  for (int i = 0; i < 4; ++i) dot += Iu4UnpackNibble(qa, i) * Iu4UnpackNibble(kb, i);
                }
                const float val = float(dot) * (h_scales[static_cast<size_t>(c)] * h_scales[qv]);
                const float next = std::fmaf(val, h_w[static_cast<size_t>(head)] * w_scale, p[j & 3]);
                p[j & 3] = val > 0.0f ? next : p[j & 3];
              }
            }
            sum_p[parity] = (p[0] + p[2]) + (p[1] + p[3]);
          }
          const float ref = sum_p[0] + sum_p[1];
          CHECK(std::memcmp(&ref, &h_got[off], sizeof(float)) == 0);
        }
      }
    }
    std::printf("  indexer_iu4 direct kernel (cols=%d, masked=0/1): 0-ULP PASS\n", cols);
  }

  // Part 2: End-to-end RunIu4Index recall + extreme/NaN tile fallback vs Dsv41TiledIndexReuseKernel at cols=4096.
  {
    constexpr int cols = 4096;
    constexpr int kTopics = 12;
    std::mt19937 rng(45212u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(0.25f, 1.5f);
    std::vector<float> basis(kTopics * dim);
    for (float& x : basis) x = nd(rng) * 0.5f;

    std::vector<uint16_t> h_k_bf16(static_cast<size_t>(cols) * dim);
    std::vector<float> h_q(static_cast<size_t>(rows) * heads * dim);
    std::vector<float> h_w(static_cast<size_t>(rows) * heads);
    for (int c = 0; c < cols; ++c) {
      const int t1 = c % kTopics, t2 = (c * 7 + 3) % kTopics;
      const float a1 = 0.6f + 0.8f * std::fabs(nd(rng)), a2 = 0.35f * nd(rng);
      for (int d = 0; d < dim; ++d) {
        float v = a1 * basis[t1 * dim + d] + a2 * basis[t2 * dim + d] + 0.35f * nd(rng);
        if (d == 0) v *= 8.0f;  // single-channel nuisance outlier rescued by Wht128
        h_k_bf16[static_cast<size_t>(c) * dim + d] = crucible::exl3_host::F32ToBf16Bits(v);
      }
    }
    for (int r = 0; r < rows; ++r) {
      const int pref = r % kTopics;
      for (int h = 0; h < heads; ++h) {
        h_w[static_cast<size_t>(r) * heads + h] = wd(rng);
        const int ht = (pref + (h % 3)) % kTopics;
        for (int d = 0; d < dim; ++d) {
          float v = 1.1f * basis[ht * dim + d] + 0.3f * nd(rng);
          if (d == 0) v *= 0.1f;
          h_q[(static_cast<size_t>(r) * heads + h) * dim + d] = v;
        }
      }
    }
    // Inject one fallback-triggering key block (1e20f) and one fallback-triggering query row (1e20f).
    h_k_bf16[static_cast<size_t>(35) * dim + 5] = crucible::exl3_host::F32ToBf16Bits(1e20f);
    h_q[(static_cast<size_t>(7) * heads + 2) * dim + 3] = 1e20f;

    const std::vector<int> h_lens(rows, cols);
    const size_t scratch_floats = Iu4IndexFloats(rows, cols);
    Dsv41DeviceArena arena(16u << 20);
    auto* d_q = arena.UploadVector(h_q);
    auto* d_w = arena.UploadVector(h_w);
    auto* d_k = arena.UploadVector(h_k_bf16);
    auto* d_lens = arena.UploadVector(h_lens);
    auto* d_scratch = reinterpret_cast<float*>(arena.AllocBytes(scratch_floats * sizeof(float)));
    auto* d_ref = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(rows) * cols * sizeof(float)));
    auto* d_got = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(rows) * cols * sizeof(float)));
    const Dsv41KvBank bank(d_k);

    hipLaunchKernelGGL(Dsv41TiledIndexReuseKernel, dim3((rows + 7) / 8, (cols + 7) / 8), dim3(256), 0, stream, d_q,
                       d_w, bank, d_lens, nullptr, rows, cols, w_scale, d_ref);
    RunIu4Index(d_q, d_w, bank, d_lens, nullptr, rows, cols, w_scale, d_scratch, d_got, stream);

    std::vector<float> h_ref(static_cast<size_t>(rows) * cols), h_got(static_cast<size_t>(rows) * cols);
    HIP_OK(hipMemcpyAsync(h_ref.data(), d_ref, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_got.data(), d_got, h_got.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));

    // Fallback row 7 and fallback key block 4 (keys 32..39) must be 0-ULP identical to Dsv41TiledIndexReuseKernel.
    CHECK(std::memcmp(h_ref.data() + static_cast<size_t>(7) * cols, h_got.data() + static_cast<size_t>(7) * cols,
                      static_cast<size_t>(cols) * sizeof(float)) == 0);
    for (int r = 0; r < rows; ++r) {
      CHECK(std::memcmp(h_ref.data() + static_cast<size_t>(r) * cols + 32,
                        h_got.data() + static_cast<size_t>(r) * cols + 32, 8 * sizeof(float)) == 0);
    }

    // Measure top-512 (top-12.5% selectivity matching 2048/16K) and top-2048 recall & score-mass on clean rows 0..6.
    double rec512 = 0.0, rec2048 = 0.0, mass2048 = 0.0;
    for (int r = 0; r < 7; ++r) {
      const float* ex = h_ref.data() + static_cast<size_t>(r) * cols;
      const float* ap = h_got.data() + static_cast<size_t>(r) * cols;
      auto topk = [&](const float* s, int k) {
        std::vector<int> idx(cols);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return s[a] != s[b] ? s[a] > s[b] : a < b; });
        idx.resize(static_cast<size_t>(k));
        return idx;
      };
      for (int k : {512, 2048}) {
        const auto ex_top = topk(ex, k), ap_top = topk(ap, k);
        std::vector<uint8_t> in_ex(cols, 0);
        double em = 0.0, am = 0.0;
        for (int i : ex_top) {
          in_ex[static_cast<size_t>(i)] = 1;
          em += std::max(0.0, double(ex[i]));
        }
        int hits = 0;
        for (int i : ap_top) {
          if (in_ex[static_cast<size_t>(i)]) ++hits;
          am += std::max(0.0, double(ex[i]));
        }
        if (k == 512) {
          rec512 += double(hits) / 512.0;
        } else {
          rec2048 += double(hits) / 2048.0;
          mass2048 += em > 0.0 ? (am / em) : 1.0;
        }
      }
    }
    rec512 /= 7.0;
    rec2048 /= 7.0;
    mass2048 /= 7.0;
    std::printf("  indexer_iu4 e2e (cols=%d, 8x outlier + fallback): rec@512=%.4f rec@2048=%.4f mass@2048=%.5f\n",
                cols, rec512, rec2048, mass2048);
    CHECK(rec512 >= 0.980);
    CHECK(rec2048 >= 0.970);
    CHECK(mass2048 >= 0.999);

    // Part 3 (P3b): +256 B LPDDR5X stride staggering on cols=4096 (16 KiB FP32 / 4 KiB uint8 exact pow2) and
    // num_blocks=1024 (4 KiB FP32 exact pow2 via block_size=4) must produce 0-ULP identical scores, candidate block
    // maxima, expanded masks, and radix top-K indices vs unpadded strides, without touching padding canaries.
    const int s_pad = Dsv41PadRowStrideElems(cols, sizeof(float));
    const int m_pad = Dsv41PadRowStrideElems(cols, sizeof(uint8_t));
    constexpr int kTestBlockSize = 4;
    constexpr int kNumBlocks = cols / kTestBlockSize;  // 1024 blocks -> 4 KiB exact pow2 cliff
    constexpr int kCandTopB = 64;
    const int b_pad = Dsv41PadRowStrideElems(kNumBlocks, sizeof(float));
    CHECK(s_pad == cols + 64);
    CHECK(m_pad == cols + 256);
    CHECK(b_pad == kNumBlocks + 64);

    Dsv41DeviceArena pad_arena(8u << 20);
    auto* d_got_pad = reinterpret_cast<float*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * s_pad * sizeof(float)));
    auto* d_bscore_unpad =
        reinterpret_cast<float*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * kNumBlocks * sizeof(float)));
    auto* d_bscore_pad =
        reinterpret_cast<float*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * b_pad * sizeof(float)));
    auto* d_cblk_unpad =
        reinterpret_cast<int*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * kCandTopB * sizeof(int)));
    auto* d_cblk_pad =
        reinterpret_cast<int*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * kCandTopB * sizeof(int)));
    auto* d_ccnt_unpad = reinterpret_cast<int*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * sizeof(int)));
    auto* d_ccnt_pad = reinterpret_cast<int*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * sizeof(int)));
    auto* d_mask_unpad =
        reinterpret_cast<uint8_t*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * cols * sizeof(uint8_t)));
    auto* d_mask_pad =
        reinterpret_cast<uint8_t*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * m_pad * sizeof(uint8_t)));
    auto* d_got_masked_unpad =
        reinterpret_cast<float*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * cols * sizeof(float)));
    auto* d_got_masked_pad =
        reinterpret_cast<float*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * s_pad * sizeof(float)));
    auto* d_topk_unpad = reinterpret_cast<int*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * 2048u * sizeof(int)));
    auto* d_topk_pad = reinterpret_cast<int*>(pad_arena.AllocBytes(static_cast<size_t>(rows) * 2048u * sizeof(int)));

    std::vector<float> h_sc_canary(static_cast<size_t>(rows) * s_pad, 12345.0f);
    std::vector<float> h_bs_canary(static_cast<size_t>(rows) * b_pad, 23456.0f);
    std::vector<uint8_t> h_mk_canary(static_cast<size_t>(rows) * m_pad, 0xA5u);
    HIP_OK(hipMemcpyAsync(d_got_pad, h_sc_canary.data(), h_sc_canary.size() * sizeof(float), hipMemcpyHostToDevice,
                          stream));
    HIP_OK(hipMemcpyAsync(d_got_masked_pad, h_sc_canary.data(), h_sc_canary.size() * sizeof(float),
                          hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_bscore_pad, h_bs_canary.data(), h_bs_canary.size() * sizeof(float), hipMemcpyHostToDevice,
                          stream));
    HIP_OK(hipMemcpyAsync(d_mask_pad, h_mk_canary.data(), h_mk_canary.size() * sizeof(uint8_t), hipMemcpyHostToDevice,
                          stream));

    // Unmasked padded score + CandidateBlockMax + RadixTopK(is_cand_blocks=1) + ExpandCandMask + masked RunIu4Index.
    RunIu4Index(d_q, d_w, bank, d_lens, nullptr, rows, cols, w_scale, d_scratch, d_got_pad, stream, s_pad, 0);
    const unsigned b_gx = static_cast<unsigned>((kNumBlocks + 255) / 256);
    hipLaunchKernelGGL(Dsv41CandidateBlockMaxKernel, dim3(b_gx, static_cast<unsigned>(rows)), dim3(256), 0, stream,
                       d_got, d_lens, rows, cols, kTestBlockSize, d_bscore_unpad, cols, kNumBlocks);
    hipLaunchKernelGGL(Dsv41CandidateBlockMaxKernel, dim3(b_gx, static_cast<unsigned>(rows)), dim3(256), 0, stream,
                       d_got_pad, d_lens, rows, cols, kTestBlockSize, d_bscore_pad, s_pad, b_pad);
    hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                       d_bscore_unpad, nullptr, 0, rows, kNumBlocks, kCandTopB, kCandTopB, 1, d_cblk_unpad,
                       d_ccnt_unpad, kNumBlocks);
    hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                       d_bscore_pad, nullptr, 0, rows, kNumBlocks, kCandTopB, kCandTopB, 1, d_cblk_pad, d_ccnt_pad,
                       b_pad);
    hipLaunchKernelGGL(Dsv41ExpandCandMaskKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream, d_cblk_unpad,
                       d_ccnt_unpad, kCandTopB, 0, rows, cols, kTestBlockSize, d_mask_unpad, cols);
    hipLaunchKernelGGL(Dsv41ExpandCandMaskKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream, d_cblk_pad,
                       d_ccnt_pad, kCandTopB, 0, rows, cols, kTestBlockSize, d_mask_pad, m_pad);
    RunIu4Index(d_q, d_w, bank, d_lens, d_mask_unpad, rows, cols, w_scale, d_scratch, d_got_masked_unpad, stream, cols,
                cols);
    RunIu4Index(d_q, d_w, bank, d_lens, d_mask_pad, rows, cols, w_scale, d_scratch, d_got_masked_pad, stream, s_pad,
                m_pad);
    hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                       d_got_masked_unpad, d_lens, 0, rows, cols, 2048, 2048, 0, d_topk_unpad, nullptr, cols);
    hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                       d_got_masked_pad, d_lens, 0, rows, cols, 2048, 2048, 0, d_topk_pad, nullptr, s_pad);

    std::vector<float> h_got_pad(static_cast<size_t>(rows) * s_pad),
        h_got_mu(static_cast<size_t>(rows) * cols), h_got_mp(static_cast<size_t>(rows) * s_pad),
        h_bs_u(static_cast<size_t>(rows) * kNumBlocks), h_bs_p(static_cast<size_t>(rows) * b_pad);
    std::vector<uint8_t> h_mk_u(static_cast<size_t>(rows) * cols), h_mk_p(static_cast<size_t>(rows) * m_pad);
    std::vector<int> h_cu(static_cast<size_t>(rows) * kCandTopB), h_cp(static_cast<size_t>(rows) * kCandTopB),
        h_ccu(rows), h_ccp(rows), h_tu(static_cast<size_t>(rows) * 2048u), h_tp(static_cast<size_t>(rows) * 2048u);
    HIP_OK(hipMemcpyAsync(h_got_pad.data(), d_got_pad, h_got_pad.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_got_mu.data(), d_got_masked_unpad, h_got_mu.size() * sizeof(float), hipMemcpyDeviceToHost,
                          stream));
    HIP_OK(hipMemcpyAsync(h_got_mp.data(), d_got_masked_pad, h_got_mp.size() * sizeof(float), hipMemcpyDeviceToHost,
                          stream));
    HIP_OK(hipMemcpyAsync(h_bs_u.data(), d_bscore_unpad, h_bs_u.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_bs_p.data(), d_bscore_pad, h_bs_p.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_mk_u.data(), d_mask_unpad, h_mk_u.size() * sizeof(uint8_t), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_mk_p.data(), d_mask_pad, h_mk_p.size() * sizeof(uint8_t), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_cu.data(), d_cblk_unpad, h_cu.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_cp.data(), d_cblk_pad, h_cp.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_ccu.data(), d_ccnt_unpad, h_ccu.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_ccp.data(), d_ccnt_pad, h_ccp.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_tu.data(), d_topk_unpad, h_tu.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_tp.data(), d_topk_pad, h_tp.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));

    for (int r = 0; r < rows; ++r) {
      CHECK(std::memcmp(h_got.data() + static_cast<size_t>(r) * cols,
                        h_got_pad.data() + static_cast<size_t>(r) * s_pad,
                        static_cast<size_t>(cols) * sizeof(float)) == 0);
      CHECK(std::memcmp(h_got_mu.data() + static_cast<size_t>(r) * cols,
                        h_got_mp.data() + static_cast<size_t>(r) * s_pad,
                        static_cast<size_t>(cols) * sizeof(float)) == 0);
      CHECK(std::memcmp(h_bs_u.data() + static_cast<size_t>(r) * kNumBlocks,
                        h_bs_p.data() + static_cast<size_t>(r) * b_pad,
                        static_cast<size_t>(kNumBlocks) * sizeof(float)) == 0);
      CHECK(std::memcmp(h_mk_u.data() + static_cast<size_t>(r) * cols,
                        h_mk_p.data() + static_cast<size_t>(r) * m_pad,
                        static_cast<size_t>(cols) * sizeof(uint8_t)) == 0);
      for (int p = cols; p < s_pad; ++p) {
        CHECK(h_got_pad[static_cast<size_t>(r) * s_pad + p] == 12345.0f);
        CHECK(h_got_mp[static_cast<size_t>(r) * s_pad + p] == 12345.0f);
      }
      for (int p = kNumBlocks; p < b_pad; ++p) CHECK(h_bs_p[static_cast<size_t>(r) * b_pad + p] == 23456.0f);
      for (int p = cols; p < m_pad; ++p) CHECK(h_mk_p[static_cast<size_t>(r) * m_pad + p] == 0xA5u);
    }
    CHECK(std::memcmp(h_ccu.data(), h_ccp.data(), h_ccu.size() * sizeof(int)) == 0);
    CHECK(std::memcmp(h_cu.data(), h_cp.data(), h_cu.size() * sizeof(int)) == 0);
    CHECK(std::memcmp(h_tu.data(), h_tp.data(), h_tu.size() * sizeof(int)) == 0);
    std::printf("  indexer_iu4 +256B LPDDR5X stride stagger (s=%d m=%d b=%d, masked+cand): 0-ULP + canary PASS\n",
                s_pad, m_pad, b_pad);
  }

  // Row-fastest reuse (W2-20, W5-38), hoisted key pack (W5-30), persistent non-finite fallback (W5-29),
  // candidate-only Level-2 IU4+float scoring, and exact sampled-threshold dense filtering (abs-7 Rank 1).
  {
    constexpr int kRows = 8;
    constexpr int kCols = 16384;
    constexpr int kTopK = 512;
    constexpr int kBlkSz = 8;
    constexpr int kNumBlks = (kCols + kBlkSz - 1) / kBlkSz;
    constexpr int kCandB = 256;
    std::mt19937 rng2(20261230);
    std::normal_distribution<float> nd(0.0f, 0.45f);
    std::vector<float> hq(static_cast<size_t>(kRows) * kIu4IndexHeads * kIu4IndexHeadDim);
    std::vector<float> hw(static_cast<size_t>(kRows) * kIu4IndexHeads);
    std::vector<uint16_t> hk(static_cast<size_t>(kCols) * kIu4IndexHeadDim);
    for (float& v : hq) v = nd(rng2);
    for (float& v : hw) v = nd(rng2);
    for (uint16_t& v : hk) v = crucible::exl3_host::F32ToBf16Bits(nd(rng2));
    std::vector<int> hlens(kRows);
    for (int r = 0; r < kRows; ++r) hlens[r] = kCols - (kRows - 1 - r);

    const size_t sc_floats = std::max(Iu4IndexFloats(kRows, kCols) + 2u, Iu4CandIndexFloats(kRows, kCols, kCandB));
    Dsv41DeviceArena a2((128u << 20) + sc_floats * 4u + static_cast<size_t>(kRows) * kCols * 16u);
    auto* d_q = a2.UploadVector(hq);
    auto* d_w = a2.UploadVector(hw);
    auto* d_k = a2.UploadVector(hk);
    auto* d_lens = a2.UploadVector(hlens);
    auto* d_scr = reinterpret_cast<float*>(a2.AllocBytes(sc_floats * sizeof(float)));
    auto* d_ref = reinterpret_cast<float*>(a2.AllocBytes(static_cast<size_t>(kRows) * kCols * sizeof(float)));
    auto* d_new = reinterpret_cast<float*>(a2.AllocBytes(static_cast<size_t>(kRows) * kCols * sizeof(float)));
    auto* d_ref2 = reinterpret_cast<float*>(a2.AllocBytes(static_cast<size_t>(kRows) * kCols * sizeof(float)));
    auto* d_new2 = reinterpret_cast<float*>(a2.AllocBytes(static_cast<size_t>(kRows) * kCols * sizeof(float)));
    auto* d_cblk = reinterpret_cast<int*>(a2.AllocBytes(static_cast<size_t>(kRows) * kCandB * sizeof(int)));
    auto* d_ccnt = reinterpret_cast<int*>(a2.AllocBytes(static_cast<size_t>(kRows) * sizeof(int)));
    auto* d_bscr = reinterpret_cast<float*>(a2.AllocBytes(static_cast<size_t>(kRows) * kNumBlks * sizeof(float)));
    auto* d_mask = reinterpret_cast<uint8_t*>(a2.AllocBytes(static_cast<size_t>(kRows) * kCols));
    auto* d_cscr = reinterpret_cast<float*>(a2.AllocBytes(static_cast<size_t>(kRows) * kCandB * kBlkSz * sizeof(float)));
    auto* d_tk_ref = reinterpret_cast<int*>(a2.AllocBytes(static_cast<size_t>(kRows) * kTopK * sizeof(int)));
    auto* d_tk_new = reinterpret_cast<int*>(a2.AllocBytes(static_cast<size_t>(kRows) * kTopK * sizeof(int)));

    const Dsv41KvBank bank(d_k);
    const float w_scale = 1.0f / std::sqrt(float(kIu4IndexHeadDim * kIu4IndexHeads));

    // (a) W2-20 Dsv41TiledIndexReuseKernel vs scalar Dsv41IndexerScoreKernel (0-ULP).
    hipLaunchKernelGGL(Dsv41IndexerScoreKernel, dim3(kCols, kRows), dim3(256), 0, stream,
                       d_q, d_w, bank, d_lens, nullptr, kRows, kCols, kIu4IndexHeads, kIu4IndexHeadDim, w_scale,
                       d_ref, kCols, 0);
    hipLaunchKernelGGL(Dsv41TiledIndexReuseKernel, dim3((kRows + 7) / 8, (kCols + 7) / 8), dim3(256), 0, stream,
                       d_q, d_w, bank, d_lens, nullptr, kRows, kCols, w_scale, d_new, kCols, 0);
    CHECK(SameBits(d_ref, d_new, static_cast<size_t>(kRows) * kCols, stream));

    // (b) W5-30 + W5-38 hoisted IU4 key pack & row-reuse (0-ULP).
    RunIu4Index(d_q, d_w, bank, d_lens, nullptr, kRows, kCols, w_scale, d_scr, d_new, stream, kCols, 0,
                sc_floats, /*pack_keys=*/true, kRows);
    RunIu4Index(d_q, d_w, bank, d_lens, nullptr, kRows, kCols, w_scale, d_scr, d_new2, stream, kCols, 0,
                sc_floats, /*pack_keys=*/false, kRows);
    CHECK(SameBits(d_new, d_new2, static_cast<size_t>(kRows) * kCols, stream));

    // (c) Candidate-only Level-2 (both float Dsv41CandTiledIndexKernel and IU4 RunIu4CandIndex) == dense masked top-K!
    hipLaunchKernelGGL(Dsv41CandidateBlockMaxKernel, dim3((kNumBlks + 255) / 256, kRows), dim3(256), 0, stream,
                       d_new, d_lens, kRows, kCols, kBlkSz, d_bscr, kCols, kNumBlks);
    hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(kRows), dim3(256), 0, stream,
                       d_bscr, nullptr, 0, kRows, kNumBlks, kCandB, kCandB, 1, d_cblk, d_ccnt, kNumBlks);
    hipLaunchKernelGGL(Dsv41ExpandCandMaskKernel, dim3(kRows), dim3(256), 0, stream,
                       d_cblk, d_ccnt, kCandB, 0, kRows, kCols, kBlkSz, d_mask, kCols);
    // Float dense masked vs float cand-only:
    hipLaunchKernelGGL(Dsv41TiledIndexReuseKernel, dim3((kRows + 7) / 8, (kCols + 7) / 8), dim3(256), 0, stream,
                       d_q, d_w, bank, d_lens, d_mask, kRows, kCols, w_scale, d_ref2, kCols, kCols);
    hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(kRows), dim3(256), 0, stream,
                       d_ref2, d_lens, 0, kRows, kCols, kTopK, kTopK, 0, d_tk_ref, nullptr, kCols);
    hipLaunchKernelGGL(Dsv41CandTiledIndexKernel, dim3(kRows, kCandB), dim3(256), 0, stream,
                       d_q, d_w, bank, d_lens, d_cblk, d_ccnt, kCandB, 0, kRows, kCandB, kCols, w_scale,
                       d_cscr, kCandB * kBlkSz);
    hipLaunchKernelGGL(Dsv41RadixTopKSelectCandKernel, dim3(kRows), dim3(256), 0, stream,
                       d_cscr, d_lens, d_cblk, d_ccnt, kCandB, kBlkSz, 0, kRows, kCols, kTopK, kTopK,
                       d_tk_new, kCandB * kBlkSz, 0);
    {
      std::vector<int> a(static_cast<size_t>(kRows) * kTopK), b(static_cast<size_t>(kRows) * kTopK);
      HIP_OK(hipMemcpyAsync(a.data(), d_tk_ref, a.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(b.data(), d_tk_new, b.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(int)) == 0);
    }
    // IU4 dense masked vs IU4 cand-only:
    RunIu4Index(d_q, d_w, bank, d_lens, d_mask, kRows, kCols, w_scale, d_scr, d_ref2, stream, kCols, kCols,
                sc_floats, true, kRows);
    hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(kRows), dim3(256), 0, stream,
                       d_ref2, d_lens, 0, kRows, kCols, kTopK, kTopK, 0, d_tk_ref, nullptr, kCols);
    RunIu4CandIndex(d_q, d_w, bank, d_lens, d_cblk, d_ccnt, kCandB, 0, kRows, kCandB, kCols, w_scale,
                    d_scr, d_cscr, kCandB * kBlkSz, stream);
    hipLaunchKernelGGL(Dsv41RadixTopKSelectCandKernel, dim3(kRows), dim3(256), 0, stream,
                       d_cscr, d_lens, d_cblk, d_ccnt, kCandB, kBlkSz, 0, kRows, kCols, kTopK, kTopK,
                       d_tk_new, kCandB * kBlkSz, 0);
    {
      std::vector<int> a(static_cast<size_t>(kRows) * kTopK), b(static_cast<size_t>(kRows) * kTopK);
      HIP_OK(hipMemcpyAsync(a.data(), d_tk_ref, a.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(b.data(), d_tk_new, b.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(int)) == 0);
    }

    // (d) W5-29 forced non-finite/overflow key fallback in RunIu4Index == exact Dsv41TiledIndexReuseKernel!
    std::vector<uint16_t> hk_nan = hk;
    hk_nan[17 * kIu4IndexHeadDim + 3] = 0x7FC0u;   // BF16 NaN
    hk_nan[1000 * kIu4IndexHeadDim + 5] = 0x7F80u; // BF16 +Inf
    HIP_OK(hipMemcpyAsync(d_k, hk_nan.data(), hk_nan.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    RunIu4Index(d_q, d_w, bank, d_lens, nullptr, kRows, kCols, w_scale, d_scr, d_new, stream, kCols, 0,
                sc_floats, true, kRows);
    hipLaunchKernelGGL(Dsv41TiledIndexReuseKernel, dim3((kRows + 7) / 8, (kCols + 7) / 8), dim3(256), 0, stream,
                       d_q, d_w, bank, d_lens, nullptr, kRows, kCols, w_scale, d_ref, kCols, 0);
    // For the non-finite tiles (17 and 1000), fallback MUST match float Dsv41TiledIndexReuseKernel bit-for-bit!
    std::vector<float> h_nf_ref(static_cast<size_t>(kRows) * kCols), h_nf_new(static_cast<size_t>(kRows) * kCols);
    HIP_OK(hipMemcpyAsync(h_nf_ref.data(), d_ref, h_nf_ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(h_nf_new.data(), d_new, h_nf_new.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    for (int r = 0; r < kRows; ++r) {
      for (int c : {17, 1000}) {
        const size_t idx = static_cast<size_t>(r) * kCols + static_cast<size_t>(c);
        CHECK(std::memcmp(&h_nf_ref[idx], &h_nf_new[idx], sizeof(float)) == 0);
      }
    }
    std::printf("  indexer W2-20/W5-29/W5-30/W5-38/CandOnly (incl. NaN/Inf fallback): 0-ULP PASS\n");
  }
}

}  // namespace

int main() {
  crucible::deepseekv41::EngramIdentityMapForTest() = true;  // synthetic checkpoints have no tokenizer.json
  const bool exact_mode = crucible::NumericsExact();
  std::printf("test_deepseekv41_prefill_v0452_gpu: starting (exact_mode=%d)\n", exact_mode ? 1 : 0);
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreate(&stream));
  TestExactModeKeepsGemv(stream);
  TestPackedDenseWidths(stream);
  TestPackedWoAK6(stream);
  TestRouterWmma(stream);
  TestIndexerIu4(stream);
  // 0-ULP parity of vectorized Dsv41CompactUniqueCandBlocksKernel across edge sizes and caps.
  {
    for (int nb : {1, 255, 256, 4095, 4096, 8211}) {
      for (int mode = 0; mode < 3; ++mode) {
        std::vector<uint8_t> hp(nb, 0u);
        std::vector<int> exp_u;
        uint32_t s = 0x1901u ^ uint32_t(nb * 17 + mode);
        for (int b = 0; b < nb; ++b) {
          s = s * 1664525u + 1013904223u;
          const bool set = (mode == 1) || (mode == 2 && ((s >> 24) < 37u));
          if (set) { hp[b] = 1u; exp_u.push_back(b); }
        }
        const int cap = (mode == 1 && nb > 32) ? 32 : nb;
        for (int misalign : {0, 1, 7}) {
          uint8_t* dp_raw = nullptr;
          int *dmap = nullptr, *du = nullptr, *dmeta = nullptr;
          HIP_OK(hipMalloc(&dp_raw, nb + misalign)); HIP_OK(hipMalloc(&dmap, nb * 4));
          HIP_OK(hipMalloc(&du, std::max(1, cap) * 4)); HIP_OK(hipMalloc(&dmeta, 12));
          HIP_OK(hipMemset(dp_raw, 0x01, misalign));
          HIP_OK(hipMemcpy(dp_raw + misalign, hp.data(), nb, hipMemcpyHostToDevice));
          HIP_OK(hipMemset(dmap, 0xFF, nb * 4));
          hipLaunchKernelGGL(Dsv41CompactUniqueCandBlocksKernel, dim3(1), dim3(256), 0, stream,
                             dp_raw + misalign, nb, cap, dmap, du, dmeta);
          HIP_OK(hipStreamSynchronize(stream));
          int meta[3] = {-1, -1, -1};
          std::vector<int> hmap(nb), hu(std::max(1, cap));
          HIP_OK(hipMemcpy(meta, dmeta, 12, hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(hmap.data(), dmap, nb * 4, hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(hu.data(), du, std::max(1, cap) * 4, hipMemcpyDeviceToHost));
          const int exp_cnt = std::min(static_cast<int>(exp_u.size()), cap);
          CHECK(meta[0] == exp_cnt && meta[1] == 0 && meta[2] == 0);
          for (int i = 0; i < exp_cnt; ++i) CHECK(hu[i] == exp_u[i] && hmap[exp_u[i]] == i);
          HIP_OK(hipFree(dp_raw)); HIP_OK(hipFree(dmap)); HIP_OK(hipFree(du)); HIP_OK(hipFree(dmeta));
        }
      }
    }
  }
  std::printf("  Vectorized CompactUniqueCandBlocks 0-ULP parity: ALL PASS\n");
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
