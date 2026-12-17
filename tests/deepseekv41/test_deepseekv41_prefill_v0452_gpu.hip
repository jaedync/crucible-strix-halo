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
#include "../../engine/model/deepseekv41/gpu_model.h"
#include "../../engine/model/deepseekv41/gpu_weights.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace crucible::deepseekv41;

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

}  // namespace

int main() {
  const bool exact_mode = crucible::NumericsExact();
  std::printf("test_deepseekv41_prefill_v0452_gpu: starting (exact_mode=%d)\n", exact_mode ? 1 : 0);
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreate(&stream));
  TestExactModeKeepsGemv(stream);
  TestPackedDenseWidths(stream);
  TestPackedWoAK6(stream);
  HIP_OK(hipStreamSynchronize(stream));
  HIP_OK(hipStreamDestroy(stream));
  if (g_failures != 0) {
    std::fprintf(stderr, "test_deepseekv41_prefill_v0452_gpu: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_deepseekv41_prefill_v0452_gpu: ALL PASS (exact_mode=%d)\n", exact_mode ? 1 : 0);
  return 0;
}
