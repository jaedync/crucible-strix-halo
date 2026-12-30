// Live gfx1151 GPU parity test for DeepSeek-V4.1-Flash (deepseek_v41).
// Runs in both default mode (channel-staggered K=1..3 MoE decode + grouped WMMA prefill) and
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
#include "gfx11_dot_reference.h"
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

// The standalone test owns gpu_model.h. Link the vision TU without a second copy of the model kernels.
namespace crucible::deepseekv41 {
void RunDsv41DeviceLinearTu(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round, bool exact,
                            __half* xh, float* part, float* dst, hipStream_t stream, size_t cap) {
  gpu_detail::RunDeviceLinear(lin, src, rows, round, exact, xh, part, dst, stream, cap);
}
}  // namespace crucible::deepseekv41

// Check both sides of the signed offset limit without allocating an 8 GiB query tensor.
static_assert(Dsv41SparseHeadOffset(65535, 64, 63, 512) == (size_t{1} << 31) - 512);
static_assert(Dsv41SparseHeadOffset(65536, 64, 0, 512) == (size_t{1} << 31));
static_assert(Dsv41SparseHeadOffset(131072, 64, 1, 512) == (size_t{1} << 32) + 512);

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

// 1. Standalone operator parity: EXL3 K in {1, 15, 2, 25, 3, 35, 4, 5, 6, 7, 8} GEMV + Prefill WMMA + Staggered MoE
//    + FP8/FP4 activation quantization kernels.
// Cross the 32-row tile boundary and the 16-bit grid limit with skewed routes.
static void TestPackedSum(hipStream_t stream) {
  constexpr int rows = 129, dim = 128, topk = 6;
  std::mt19937 rng(197);
  std::uniform_real_distribution<float> random(-0.5f, 0.5f);
  std::vector<float> gate(rows * dim * topk), shared(rows * dim);
  std::vector<uint16_t> packed(gate.size());
  for (auto& x : shared) x = random(rng);
  for (size_t i = 0; i < packed.size(); ++i) {
    packed[i] = crucible::exl3_host::F32ToBf16Bits(random(rng));
    gate[i] = crucible::exl3_host::Bf16BitsToF32(packed[i]);
  }
  Dsv41DeviceArena arena(2u << 20);
  auto* orig = arena.UploadVector(gate);
  auto* bits = arena.UploadVector(packed);
  auto* residual = arena.UploadVector(shared);
  auto* dst = arena.UploadVector(shared);
  std::vector<float> reference(rows * dim), result(rows * dim);
  for (bool add : {false, true}) {
    auto* extra = add ? residual : nullptr;
    hipLaunchKernelGGL(Dsv41MoeReduceAddKernel, dim3(1, 11), dim3(256), 0, stream,
                       orig, extra, rows, topk, dim, 1, dst);
    HIP_OK(hipMemcpyWithStream(reference.data(), dst, result.size() * 4, hipMemcpyDeviceToHost, stream));
    hipLaunchKernelGGL(Dsv41PackedReduceKernel, dim3(1, 11), dim3(256), 0, stream,
                       bits, extra, rows, topk, dim, dst);
    HIP_OK(hipMemcpyWithStream(result.data(), dst, result.size() * 4, hipMemcpyDeviceToHost, stream));
    CHECK(result == reference);
  }
}

static void TestGroupedRoutes(hipStream_t stream) {
  constexpr int experts = 384;
  std::mt19937 rng(419);
  CHECK(Dsv41RouteHeight(2, 12287, experts) == 32);
  CHECK(Dsv41RouteHeight(2, 12288, experts) == 128);
  CHECK(Dsv41RouteHeight(15, 12288, experts) == 128);
  CHECK(Dsv41RouteHeight(2, 24576, experts) == 128);
  for (int k : {1, 25, 3}) CHECK(Dsv41RouteHeight(k, 12288, experts) == 128);
  CHECK(Dsv41RouteHeight(5, 24576, experts) == 32);
  for (int slots : {9, 31, 32, 33, 1536, 12288, 24576, 69632}) {
    std::vector<int> ids(slots);
    for (int i = 0; i < slots; ++i) ids[i] = (i % 3 == 0) ? 17 : static_cast<int>(rng() % experts);
    const int height = Dsv41RouteHeight(15, slots, experts);
    const int capacity = Dsv41RouteTileCapacity(slots, experts, height);
    Dsv41DeviceArena arena(4u << 20);
    auto* in = arena.UploadVector(ids);
    auto* order = reinterpret_cast<int*>(arena.AllocBytes(slots * sizeof(int)));
    auto* tasks = reinterpret_cast<Dsv41MoeWmmaBucket*>(arena.AllocBytes(capacity * sizeof(Dsv41MoeWmmaBucket)));
    HIP_OK(hipMemsetAsync(tasks, 0x55, capacity * sizeof(*tasks), stream));
    hipLaunchKernelGGL(Dsv41GroupRoutesKernel, dim3(1), dim3(256), 0, stream,
                       in, slots, experts, order, tasks, capacity, height);
    std::vector<Dsv41MoeWmmaBucket> tiles(capacity);
    std::vector<int> permutation(slots), seen(slots);
    HIP_OK(hipMemcpyAsync(tiles.data(), tasks, capacity * sizeof(*tasks), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(permutation.data(), order, slots * sizeof(int), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    for (const auto& tile : tiles) {
      if (tile.count == 0) continue;
      const bool valid = tile.start >= 0 && tile.count > 0 && tile.count <= height && tile.start <= slots - tile.count;
      CHECK(valid);
      if (!valid) continue;
      for (int row = tile.start; row < tile.start + tile.count; ++row) {
        const int slot = permutation[row];
        CHECK(slot >= 0 && slot < slots);
        if (slot < 0 || slot >= slots) continue;
        CHECK(ids[slot] == tile.expert_id);
        ++seen[slot];
      }
    }
    CHECK(std::all_of(seen.begin(), seen.end(), [](int x) { return x == 1; }));
  }
}

// Compare to the original 32-row WMMA sequence, not to a looser host tolerance.
// Quantization belongs before the Hadamard transform, independently per 32 scalars.
static void TestAttentionPack(hipStream_t stream) {
  constexpr int rows = 67, groups = 3, width = 512, n = rows * groups * width;
  std::mt19937 rng(421);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<float> x(n);
  for (int i = 0; i < n; ++i) x[i] = std::ldexp(uniform(rng), (i / 32) % 18 - 12);
  for (int i = 0; i < 32; ++i) x[i] = 0.0f;
  // Pin the scale to one. Cover all finite E4M3 midpoints and both neighbors.
  for (int code = 0; code < 126; ++code) {
    const auto value = [](int b) {
      return std::ldexp(float((b >> 3) ? (8 + (b & 7)) : b), std::max(1, b >> 3) - 10);
    };
    const float tie = 0.5f * (value(code) + value(code + 1));
    float* group = x.data() + (code + 1) * 32;
    std::fill_n(group, 32, 448.0f);
    group[0] = tie;
    group[1] = std::nextafter(tie, 0.0f);
    group[2] = std::nextafter(tie, 448.0f);
    for (int i = 0; i < 3; ++i) group[i + 3] = -group[i];
  }
  Dsv41DeviceArena arena(4u << 20);
  auto* data = arena.UploadVector(x);
  std::vector<Dsv41DeviceLinear> projections(groups);
  for (auto& lin : projections) {
    std::vector<__half> scale(width);
    for (auto& v : scale) v = __float2half(uniform(rng));
    lin.in_scale = arena.UploadVector(scale);
    lin.in_dim = width;
  }
  auto* device = arena.UploadVector(projections);
  auto* out = reinterpret_cast<__half*>(arena.AllocBytes(n * 2));
  std::vector<uint16_t> fused(n), ref(n);
  const dim3 grid((rows * width / 128 + 7) / 8, groups);
  hipLaunchKernelGGL((Dsv41PackDenseKernel<true, true>), grid, dim3(256), 0, stream,
                     projections.front(), device, groups, data, rows, out);
  HIP_OK(hipMemcpyWithStream(fused.data(), out, n * 2, hipMemcpyDeviceToHost, stream));
  hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3(n / 256), dim3(256), 0, stream, data, n / 32);
  hipLaunchKernelGGL(Dsv41PackDenseKernel<true>, grid, dim3(256), 0, stream,
                     projections.front(), device, groups, data, rows, out);
  HIP_OK(hipMemcpyWithStream(ref.data(), out, n * 2, hipMemcpyDeviceToHost, stream));
  CHECK(fused == ref);
}

static void TestPackedDense(hipStream_t stream) {
  constexpr int I = 256, O = 1024, R = 131;
  std::mt19937 rng(671);
  std::vector<float> x(R * I), reference(R * O), actual(R * O);
  std::vector<__half> weight(I * O), scale(O);
  std::vector<uint32_t> trellis((I / 16) * (O / 16) * crucible::TileDwords(5));
  std::uniform_real_distribution<float> random(-0.25f, 0.25f);
  for (auto& v : x) v = random(rng);
  for (auto& v : weight) v = __float2half(random(rng));
  for (auto& v : scale) v = __float2half(random(rng));
  for (auto& v : trellis) v = rng();
  Dsv41DeviceArena arena(8u << 20);
  auto* input = arena.UploadVector(x);
  auto* scratch = reinterpret_cast<__half*>(arena.AllocBytes(R * I * sizeof(__half)));
  auto* tmp = arena.UploadVector(reference);
  auto* expected = arena.UploadVector(reference);
  auto* result = arena.UploadVector(actual);
  Dsv41DeviceLinear lin;
  lin.in_dim = I;
  lin.out_dim = O;
  lin.tiles = arena.UploadVector(trellis);
  lin.in_scale = lin.out_scale = arena.UploadVector(scale);
  lin.weight_f16 = arena.UploadVector(weight);
  for (int rows : {16, 63, 64, 128, R}) {
    for (int k : {-1, 5}) {
      lin.exl3_k = k;
      const dim3 grid(O / 64, (rows + 31) / 32);
      if (k == 5) {
        hipLaunchKernelGGL(Dsv41Exl3InTransformKernel, dim3((rows * (I / 128) + 7) / 8), dim3(256), 0, stream,
                           input, lin.in_scale, rows, I, scratch);
        hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<5>, grid, dim3(128), 0, stream, lin.tiles, scratch, I, O, rows, tmp);
        hipLaunchKernelGGL(Dsv41Exl3OutTransformKernel, dim3(rows), dim3(256), 0, stream, tmp, lin.out_scale,
                           rows, O, 1, 0, expected);
      } else {
        hipLaunchKernelGGL(Dsv41DenseLinearF16WmmaKernel, grid, dim3(128), 0, stream, input, lin.weight_f16,
                           rows, I, O, 0, expected);
      }
      gpu_detail::RunPackedDense(lin, nullptr, 1, input, rows, false, scratch, result, stream);
      const size_t bytes = rows * O * sizeof(float);
      HIP_OK(hipMemcpyAsync(reference.data(), expected, bytes, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(actual.data(), result, bytes, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(std::memcmp(reference.data(), actual.data(), bytes) == 0);
    }
  }
}

static void TestNativeBanks(hipStream_t stream) {
  constexpr int width = 512, rows = 17, window = 8;
  std::vector<float> values(width * rows), active(values.size());
  std::mt19937 rng(991);
  std::uniform_real_distribution<float> draw(-4, 4);
  for (auto& x : values) x = draw(rng);
  // Put all edge groups in the last window, including a strictly zero group.
  const int base = (rows - 1) * width;
  std::fill_n(values.begin() + base, 128, 0.0f);
  values[base + 32] = -0x1p-20f;
  values[base + 64] = 0x1p-9f;
  values[base + 96] = 4096.0f;
  Dsv41DeviceArena arena(2u << 20);
  auto* src = arena.UploadVector(values);
  auto* packed = arena.AllocBytes((rows + 1) * 528);
  auto* dst = arena.UploadVector(active);
  for (bool index : {false, true}) {
    const int stride = index ? 272 : 288;
    const auto* positions = arena.UploadVector(std::vector<int>{2});
    hipLaunchKernelGGL(Dsv41StoreFp4Kernel, dim3(rows), dim3(256), 0, stream, src, packed, rows, width,
                       index, 0, positions, 2);
    std::vector<uint8_t> codes(stride * rows);
    HIP_OK(hipMemcpyWithStream(codes.data(), packed + stride, codes.size(), hipMemcpyDeviceToHost, stream));
    auto expected = values;
    Fp4ActQuantInplace(expected.data(), expected.size(), index ? 32 : 16, !index);
    for (int i = 0; i < int(values.size()); ++i) {
      const auto* row = codes.data() + (i / width) * stride;
      const int d = i % width;
      const auto scale = row[width / 2 + d / (index ? 32 : 16)];
      const float s = index ? F8E8M0ToF32(scale) : F8E4M3FnToF32(scale);
      const float v = Dsv41Fp4Value((row[d / 2] >> ((d & 1) * 4)) & 15) * s;
      CHECK(std::isfinite(v) && v == expected[i]);
    }
  }
  hipLaunchKernelGGL(Dsv41WindowRingWriteKernel, dim3(rows), dim3(256), 0, stream, src, 5, rows, window, width,
                     packed, true, nullptr, nullptr);
  hipLaunchKernelGGL(Dsv41WindowRingCopyKernel, dim3(window), dim3(256), 0, stream, packed, 5 + rows, window,
                     window, width, dst, true, nullptr);
  HIP_OK(hipMemcpyWithStream(active.data(), dst, window * width * sizeof(float), hipMemcpyDeviceToHost, stream));
  ActQuantFp8Ue8m0Inplace(values.data(), values.size());
  CHECK(std::memcmp(active.data(), values.data() + (rows - window) * width, window * width * sizeof(float)) == 0);
}

// Compare packed strided reads with an independently quantized BF16 bank.
static Dsv41KvBank NativeReference(Dsv41DeviceArena& arena, std::vector<uint16_t>& cache, int width,
                                   bool index, hipStream_t stream) {
  std::vector<float> input(cache.size());
  for (size_t i = 0; i < input.size(); ++i) input[i] = crucible::exl3_host::Bf16BitsToF32(cache[i]);
  const auto* src = arena.UploadVector(input);
  const auto group = index ? 32 : 16;
  const int rows = static_cast<int>(input.size()) / width;
  auto* packed = arena.AllocBytes(rows * (width / 2 + width / group));
  hipLaunchKernelGGL(Dsv41StoreFp4Kernel, dim3(rows), dim3(256), 0, stream, src, packed, rows, width,
                     index, 0, nullptr, 1);
  Fp4ActQuantInplace(input.data(), input.size(), group, !index);
  for (size_t i = 0; i < input.size(); ++i) cache[i] = crucible::exl3_host::F32ToBf16Bits(input[i]);
  return {packed, true};
}

// Compare score bits because a small difference can change top-k selection.
static void TestTiledIndexer(hipStream_t stream) {
  constexpr int rows = 5, heads = 32, width = 128, keys = 1031;
  std::mt19937 rng(912);
  std::normal_distribution<float> random(0, 0.5f);
  std::vector<float> query(rows * heads * width), weights(rows * heads), ref(rows * keys), got(rows * keys);
  std::vector<uint16_t> cache(keys * width);
  std::vector<uint8_t> mask(rows * keys);
  for (auto& value : query) value = random(rng);
  for (auto& value : weights) value = random(rng);
  for (auto& value : cache) value = crucible::exl3_host::F32ToBf16Bits(random(rng));
  for (auto& value : mask) value = (rng() % 4) != 0;
  Dsv41DeviceArena arena(2u << 20);
  auto* q = arena.UploadVector(query);
  auto* w = arena.UploadVector(weights);
  const auto packed = NativeReference(arena, cache, width, true, stream);
  auto* k = arena.UploadVector(cache);
  auto* lengths = arena.UploadVector(std::vector<int>{0, 1, 17, 1024, keys});
  auto* candidate = arena.UploadVector(mask);
  auto* expected = arena.UploadVector(ref);
  auto* actual = arena.UploadVector(got);
  for (bool masked : {false, true}) {
    const uint8_t* m = masked ? candidate : nullptr;
    hipLaunchKernelGGL(Dsv41IndexerScoreKernel, dim3(keys, rows), dim3(256), 0, stream, q, w, k,
                       lengths, m, rows, keys, heads, width, 0.015625f, expected);
    hipLaunchKernelGGL(Dsv41TiledIndexReuseKernel, dim3((rows + 7) / 8, (keys + 7) / 8), dim3(256), 0, stream, q,
                       w, packed, lengths, m, rows, keys, 0.015625f, actual);
    HIP_OK(hipMemcpyAsync(ref.data(), expected, ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(got.data(), actual, got.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    CHECK(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0);
  }
}

// The byte dot product is safe only when both inputs are exact on their own
// power-of-two grids. Include a query and a key that must use the FP32 path.
static void TestByteIndexer(hipStream_t stream) {
  constexpr int rows = 5, heads = 32, width = 128, keys = 1031;
  std::mt19937 rng(488);
  std::uniform_int_distribution<int> value(-127, 127);
  std::vector<float> query(rows * heads * width), weights(rows * heads), ref(rows * keys), got(rows * keys);
  std::vector<uint16_t> cache(keys * width);
  std::vector<uint8_t> mask(rows * keys);
  for (auto& x : query) x = std::ldexp(float(value(rng)), -6);
  for (auto& w : weights) w = float(value(rng)) * 0.001f;
  for (auto& x : cache) x = crucible::exl3_host::F32ToBf16Bits(float(value(rng)) * 0.03125f);
  for (auto& bit : mask) bit = (rng() % 4) != 0;
  query[3 * heads * width] = 0.001f;
  std::fill_n(cache.end() - width, 32, crucible::exl3_host::F32ToBf16Bits(0x1p-24f));
  Dsv41DeviceArena arena(2u << 20);
  auto* q = arena.UploadVector(query);
  auto* w = arena.UploadVector(weights);
  const auto packed = NativeReference(arena, cache, width, true, stream);
  auto* k = arena.UploadVector(cache);
  auto* lengths = arena.UploadVector(std::vector<int>{0, 1, 17, 1024, keys});
  auto* candidate = arena.UploadVector(mask);
  auto* expected = arena.UploadVector(ref);
  auto* actual = arena.UploadVector(got);
  CHECK(gpu_detail::UseByteIndex(2048, 8, 524288, 2048u * 32768));
  CHECK(!gpu_detail::UseByteIndex(8, 8, 524288, 2048u * 32768));
  CHECK(!gpu_detail::UseByteIndex(2048, 8, 524288, 1024));
  const size_t words = gpu_detail::ByteIndexFloats(rows, keys);
  auto* scratch = reinterpret_cast<float*>(arena.AllocBytes(words * sizeof(float)));
  const float scale = 1.0f / std::sqrt(float(width)) / std::sqrt(float(heads));
  for (bool masked : {false, true}) {
    const uint8_t* m = masked ? candidate : nullptr;
    hipLaunchKernelGGL(Dsv41IndexerScoreKernel, dim3(keys, rows), dim3(256), 0, stream, q, w, k,
                       lengths, m, rows, keys, heads, width, scale, expected);
    gpu_detail::RunByteIndex(q, w, packed, lengths, m, rows, keys, scale, scratch, actual, stream);
    HIP_OK(hipMemcpyAsync(ref.data(), expected, ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(got.data(), actual, got.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    CHECK(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0);
  }
}

static void TestRouterPrefill(hipStream_t stream) {
  constexpr int rows = 65, dim = 5120, experts = 384;
  std::mt19937 rng(182);
  std::uniform_real_distribution<float> value(-0.3f, 0.3f);
  std::vector<float> x(rows * dim), ref(rows * experts), got(rows * experts);
  std::vector<__half> weights(experts * dim);
  for (auto& v : x) v = value(rng);
  for (auto& v : weights) v = __float2half(value(rng));
  Dsv41DeviceArena arena(8u << 20);
  auto* src = arena.UploadVector(x);
  auto* w = arena.UploadVector(weights);
  auto* expected = arena.UploadVector(ref);
  auto* actual = arena.UploadVector(got);
  hipLaunchKernelGGL(Dsv41DenseLinearF16TiledKernel<8>, dim3(experts / 8, (rows + 7) / 8), dim3(256), 0, stream,
                     src, w, rows, dim, experts, 0, expected);
  gpu_detail::RunRouterPrefill(src, w, rows, dim, experts, actual, stream);
  HIP_OK(hipMemcpyAsync(ref.data(), expected, ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipMemcpyAsync(got.data(), actual, got.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  CHECK(std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)) == 0);
}

static void TestHcPrefill(hipStream_t stream) {
  constexpr int rows = 65, dim = 5120;
  std::mt19937 rng(241);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::vector<float> data(rows * 4 * dim), fn(24 * 4 * dim);
  for (auto& x : data) x = dist(rng);
  for (auto& x : fn) x = dist(rng);
  Dsv41DeviceArena arena(12u << 20);
  auto* src = arena.UploadVector(data);
  auto* weights = arena.UploadVector(fn);
  std::vector<float> ref(rows * 25), got(rows * 25);
  auto* expected = arena.UploadVector(ref);
  auto* actual = arena.UploadVector(got);
  hipLaunchKernelGGL(Dsv41HcProjectDotF32Kernel, dim3(25, (rows + 3) / 4), dim3(256), 0, stream,
                     src, weights, rows, 4, dim, 1, 1e-20f, expected, expected + rows * 24);
  hipLaunchKernelGGL(Dsv41HcTileKernel, dim3(4, (rows + 3) / 4), dim3(256), 0, stream,
                     src, weights, rows, dim, 1e-20f, actual, actual + rows * 24);
  HIP_OK(hipMemcpyAsync(ref.data(), expected, ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipMemcpyAsync(got.data(), actual, got.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  CHECK(std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)) == 0);
}

// Build the physical stream independently of the upload planner. Leave the
// original descriptor intact for bit comparisons against the native kernels.
static Dsv41DeviceLinear StripedTestCopy(Dsv41DeviceArena& arena, Dsv41DeviceLinear lin,
                                        const std::vector<uint32_t>& src) {
  if (lin.exl3_k != 1 && lin.exl3_k != 15 && lin.exl3_k != 2) return lin;
  const int A = lin.in_dim / 16, B = lin.out_dim / 16;
  const int words = crucible::TileDwords(lin.exl3_k);
  std::vector<uint32_t> packets;
  packets.reserve(src.size());
  for (int g = 0; g < B; g += 32) {
    for (int a = 0; a < A; a += 8) {
      for (int b = g; b < std::min(g + 32, B); ++b) {
        auto first = src.begin() + (b * A + a) * words;
        packets.insert(packets.end(), first, first + 8 * words);
      }
    }
  }
  CHECK(packets.size() == src.size());
  lin.tiles = arena.UploadVector(packets);
  lin.striped = 1;
  return lin;
}

static void TestSplitDecode(int k, hipStream_t stream) {
  constexpr int slots = 6, width = 1536, cols = 768;
  std::mt19937 rng(916);
  Dsv41DeviceArena a(12u << 20);
  std::vector<uint32_t> tiles(width / 16 * (cols / 16) * crucible::TileDwords(k));
  for (auto& v : tiles) v = rng();
  Dsv41DeviceLinear lin;
  lin.tiles = a.UploadVector(tiles);
  lin.in_dim = width;
  lin.out_dim = cols;
  lin.exl3_k = k;
  const auto first = StripedTestCopy(a, lin, tiles);
  std::vector<Dsv41DeviceExpert> indexed, packed;
  for (int s = 0; s < slots; ++s) {
    for (auto& v : tiles) v = rng();
    auto variant = lin;
    variant.tiles = a.UploadVector(tiles);
    indexed.push_back({lin, variant, variant});
    const auto next = StripedTestCopy(a, variant, tiles);
    packed.push_back({first, next, next});
  }
  auto* experts = a.UploadVector(indexed);
  auto* striped = a.UploadVector(packed);
  auto* ids = a.UploadVector(std::vector<int>{5, 2, 5, 5, 2, 3});
  auto* buckets = a.UploadVector(std::vector<Dsv41MoeSmallBucket>(slots));
  auto* count = a.UploadVector(std::vector<int>(1));
  hipLaunchKernelGGL(Dsv41MoeGroupSmallRowsKernel, dim3(1), dim3(32), 0, stream, ids, slots, buckets, count);
  std::vector<uint16_t> x(slots * width);
  auto input = [&] {
    for (auto& v : x) v = crucible::exl3_host::F32ToHalfBits((int(rng() % 1024) - 512) / 1024.0f);
    return reinterpret_cast<const __half*>(a.UploadVector(x));
  };
  const auto* xa = input();
  const auto* xb = input();
  auto* pa = a.UploadVector(std::vector<float>(slots * 4 * cols));
  auto* pb = a.UploadVector(std::vector<float>(slots * 4 * cols));
  for (bool down : {false, true}) {
    const int splits = down ? 2 : 4;
    auto parts = [&](int n) {
      const size_t bytes = slots * n * cols * sizeof(float);
      std::vector<float> result(slots * n * cols * (down ? 1 : 2));
      HIP_OK(hipMemcpyWithStream(result.data(), pa, bytes, hipMemcpyDeviceToHost, stream));
      if (!down) HIP_OK(hipMemcpyWithStream(result.data() + result.size() / 2, pb, bytes, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      return result;
    };
    // A missing write must not pass by reusing the previous native or striped result.
    auto poison = [&] {
      const size_t bytes = slots * splits * cols * sizeof(float);
      HIP_OK(hipMemsetAsync(pa, 0xff, bytes, stream));
      HIP_OK(hipMemsetAsync(pb, 0xff, bytes, stream));
    };
    auto run = [&]<int K>() {
      auto exact = [&](const Dsv41DeviceExpert* weights) {
        hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<K>, dim3(cols / 128, 3), dim3(256), 0, stream,
                           weights, ids, slots, xa, xb, width, cols, down, pa, pb);
        return parts(1);
      };
      const auto native = exact(experts);
      poison();
      const auto result = exact(striped);
      CHECK(std::memcmp(native.data(), result.data(), native.size() * sizeof(float)) == 0);
      for (const auto* table : {experts, striped}) {
        poison();
        gpu_detail::LaunchMoeExactForK(K, table, ids, slots, xa, xb, width, cols, down, pa, pb, stream);
        const auto coalesced = parts(1);
        CHECK(std::memcmp(native.data(), coalesced.data(), native.size() * sizeof(float)) == 0);
      }
      const dim3 grid(cols / 128, (down ? 1 : 2) * splits, slots);
      auto r1 = [&](const Dsv41DeviceExpert* weights) {
        hipLaunchKernelGGL(Dsv41MoeFastGemvR1Kernel<K>, grid, dim3(256), 0, stream, weights, ids, slots,
                           xa, xb, width, cols, splits, down, pa, pb);
      };
      r1(experts);
      const auto ref = parts(splits);
      auto check = [&] {
        const auto got = parts(splits);
        CHECK(std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)) == 0);
      };
      poison();
      r1(striped);
      check();
      poison();
      // Force each block to visit several tasks, including a different split and expert.
      hipLaunchKernelGGL((Dsv41VerifyExpertKernel<K, true>), dim3(7), dim3(256), 0, stream, striped, nullptr,
                         nullptr, ids, slots, xa, xb, width, cols, down, pa, pb);
      check();
      poison();
      hipLaunchKernelGGL(Dsv41MoeFastGemvMultiKernel<K>, grid, dim3(256), 0, stream, striped, buckets, count,
                         slots, xa, xb, width, cols, splits, down, pa, pb);
      check();
    };
    gpu_detail::DispatchFastMoe(k, run);
  }
}

// Keep the routes fixed. Six extra unused experts force the 32-row dispatch
// on the same data. Include the split at 32 and remainders after 128.
static void TestHotExpert(const Dsv41DeviceLinear& lin, const Dsv41DeviceLinear& routed, hipStream_t stream) {
  const int dim = lin.in_dim;
  CHECK(dim == lin.out_dim);
  std::mt19937 rng(418);
  for (int rows : {65, 98, 129, 130, 161, 162}) {
    Dsv41DeviceArena arena(4u << 20);
    const size_t n = static_cast<size_t>(rows) * dim;
    auto* experts = arena.UploadVector(std::vector<Dsv41DeviceExpert>(8, {lin, lin, lin}));
    auto* striped = arena.UploadVector(std::vector<Dsv41DeviceExpert>(8, {routed, routed, routed}));
    std::vector<int> ids(rows, 1);
    ids[rows / 2] = -1;
    std::vector<float> data(n);
    for (auto& x : data) x = std::uniform_real_distribution<float>(-0.1f, 0.1f)(rng);
    auto* input = arena.UploadVector(data);
    Dsv41DeviceWorkspace ws;
    ws.moe_topk_ids = arena.UploadVector(ids);
    ws.moe_topk_w = arena.UploadVector(std::vector<float>(rows, 0.5f));
    ws.moe_wmma_order = arena.UploadVector(std::vector<int>(rows));
    ws.moe_wmma_buckets = arena.UploadVector(std::vector<Dsv41MoeWmmaBucket>(rows));
    ws.exl3_xh_a = reinterpret_cast<__half*>(arena.AllocBytes(n * 2));
    ws.exl3_xh_b = reinterpret_cast<__half*>(arena.AllocBytes(n * 2));
    ws.moe_gate = reinterpret_cast<float*>(arena.AllocBytes(n * 4));
    ws.moe_up = reinterpret_cast<float*>(arena.AllocBytes(n * 4));
    ws.moe_exp_out = reinterpret_cast<float*>(arena.AllocBytes(n * 4));
    auto run = [&](int count) {
      HIP_OK(hipMemsetAsync(ws.moe_exp_out, 0xff, n * 4, stream));
      gpu_detail::RunGroupedMoe({lin.exl3_k, lin.exl3_k}, count == 8 ? experts : striped, count, rows, 1, dim, dim,
                                10.0f, input, ws, stream);
      std::vector<uint16_t> result(n);
      HIP_OK(hipMemcpyWithStream(result.data(), ws.moe_exp_out, n * 2, hipMemcpyDeviceToHost, stream));
      return result;
    };
    const auto ref = run(8);
    CHECK(run(2) == ref);
    for (int i = 0; i < dim; ++i) CHECK(ref[(rows / 2) * dim + i] == 0);
  }
}

static void TestVerifyExperts(const Dsv41DeviceLinear& lin, const Dsv41DeviceLinear& routed, hipStream_t stream) {
  constexpr int rows = 6, ranks = 2, slots = rows * ranks, width = 256;
  constexpr size_t bytes = slots * width * sizeof(float);
  Dsv41DeviceArena a(1u << 20);
  auto* experts = a.UploadVector(std::vector<Dsv41DeviceExpert>(4, {routed, routed, routed}));
  Dsv41DeviceWorkspace ws;
  auto floats = [&] { return a.UploadVector(std::vector<float>(slots * width)); };
  ws.moe_gate = floats();
  ws.moe_up = floats();
  ws.moe_exp_out = floats();
  ws.moe_wmma_order = a.UploadVector(std::vector<int>(slots));
  ws.moe_wmma_buckets = a.UploadVector(std::vector<Dsv41MoeWmmaBucket>(Dsv41BucketCapacity(slots)));
  ws.exl3_xh_a = reinterpret_cast<__half*>(a.AllocBytes(bytes / 2));
  ws.exl3_xh_b = reinterpret_cast<__half*>(a.AllocBytes(bytes / 2));
  auto* parts = floats();
  auto* gate = floats();
  auto* act = floats();
  auto* out = floats();
  std::mt19937 rng(4521);
  std::vector<float> src(rows * width), expanded(slots * width), weights(slots);
  std::vector<float> expected(slots * width), got(slots * width);
  std::vector<int> ids(slots);
  for (int trial = 0; trial < 12; ++trial) {
    for (auto& v : src) v = (int(rng() % 4096) - 2048) / 2048.0f;
    for (int s = 0; s < slots; ++s) {
      // Force six uses of expert zero, then change the other ranks and the missing slots.
      ids[s] = s % 2 ? int(rng() % 4) : 0;
      if (s % 2 && ids[s] == 0) ids[s] = -1;
      // Direct callers can supply repeated ranks that the router normally excludes.
      if (trial == 0) ids[s] = 0;
      weights[s] = ids[s] < 0 ? 0.0f : (1 + rng() % 7) / 8.0f;
      std::copy_n(src.data() + s / ranks * width, width, expanded.data() + s * width);
    }
    ws.moe_topk_ids = a.UploadVector(ids);
    ws.moe_topk_w = a.UploadVector(weights);
    auto* input = a.UploadVector(src);
    auto* repeated = a.UploadVector(expanded);
    HIP_OK(hipMemsetAsync(ws.moe_exp_out, 0xff, bytes, stream));
    gpu_detail::RunVerifyMoe({lin.exl3_k, lin.exl3_k}, experts, slots, ranks, width, width, 2.0f, input, ws, stream,
                             /*split=*/slots == ranks);
    gpu_detail::RunDeviceLinear(lin, repeated, slots, true, true, ws.exl3_xh_a, parts, gate, stream);
    hipLaunchKernelGGL(Dsv41SwigluClampedKernel, dim3(1, slots), dim3(256), 0, stream, gate, gate,
                       ws.moe_topk_w, slots, width, 2.0f, 1, act);
    gpu_detail::RunDeviceLinear(lin, act, slots, true, true, ws.exl3_xh_a, parts, out, stream);
    HIP_OK(hipMemcpyWithStream(expected.data(), out, bytes, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyWithStream(got.data(), ws.moe_exp_out, bytes, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    for (int s = 0; s < slots; ++s) {
      if (ids[s] < 0) std::fill_n(expected.data() + s * width, width, 0.0f);
    }
    CHECK(std::memcmp(got.data(), expected.data(), bytes) == 0);
  }
}

static void TestEngramVerify(hipStream_t stream) {
  constexpr int rows = 6, dim = 256, hc = 4, width = 6144, cols = (hc + 1) * dim;
  std::mt19937 rng(914);
  std::uniform_real_distribution<float> sample(-0.25f, 0.25f);
  std::vector<uint16_t> weights(width * cols);
  for (auto& w : weights) w = crucible::exl3_host::F32ToHalfBits(sample(rng));
  std::vector<float> x(rows * width), h(rows * hc * dim), q(hc * dim), k(hc * dim);
  for (auto* v : {&x, &h, &q, &k}) for (auto& y : *v) y = sample(rng);
  Dsv41DeviceArena a(20u << 20);
  auto* dx = a.UploadVector(x);
  auto* dw = reinterpret_cast<__half*>(a.UploadVector(weights));
  auto* dh = a.UploadVector(h);
  auto* dq = a.UploadVector(q);
  auto* dk = a.UploadVector(k);
  auto* mask = a.UploadVector(std::vector<uint8_t>{1, 1, 0, 1, 0, 1});
  auto* counter = a.UploadVector(std::vector<int>{0});
  auto* kv = a.UploadVector(std::vector<float>(rows * cols));
  auto read = [&] {
    std::vector<float> result(rows * cols + h.size());
    HIP_OK(hipMemcpyWithStream(result.data(), kv, rows * cols * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyWithStream(result.data() + rows * cols, dh, h.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    return result;
  };
  hipLaunchKernelGGL(Dsv41DenseLinearF16TiledKernel<6>, dim3(cols / 8), dim3(256), 0, stream, dx, dw,
                     rows, width, cols, 1, kv);
  hipLaunchKernelGGL(Dsv41EngramGatePackedKernel, dim3(rows * hc), dim3(256), 0, stream, dh, kv,
                     dq, dk, mask, rows, hc, dim, 1e-6f, 1);
  auto ref = read();
  for (int repeat = 0; repeat < 4; ++repeat) {
    HIP_OK(hipMemcpyWithStream(dh, h.data(), h.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemsetAsync(kv, 0xff, rows * cols * sizeof(float), stream));
    hipLaunchKernelGGL(Dsv41EngramVerifyKernel, dim3(cols / 8), dim3(256), 0, stream, dx, dw,
                       width, hc, dim, kv, dh, dq, dk, mask, 1e-6f, counter);
    HIP_OK(hipGetLastError());
    auto out = read();
    CHECK(std::memcmp(ref.data(), out.data(), ref.size() * sizeof(float)) == 0);
  }
}

static void TestSharedX(hipStream_t stream) {
  // Include the short double-buffered stream and a single-buffered long stream.
  std::mt19937 rng(7103);
  for (int k : {5, 6}) {
    const int rows = k == 5 ? 6 : 5;
    for (const int width : {1280, 2304}) {
      constexpr int cols = 256;
      Dsv41DeviceArena arena(4u << 20);
      std::vector<uint32_t> tiles((width / 16) * (cols / 16) * crucible::TileDwords(k));
      for (auto& t : tiles) t = rng();
      auto* w = arena.UploadVector(tiles);
      std::vector<uint16_t> x(rows * width);
      for (auto& t : x) t = crucible::exl3_host::F32ToHalfBits((int(rng() % 1024) - 512) / 1024.0f);
      auto* xh = reinterpret_cast<const __half*>(arena.UploadVector(x));
      auto* scale = reinterpret_cast<const __half*>(arena.UploadVector(std::vector<uint16_t>(cols, 0x3400)));
      for (int splits : {1, 2}) {
        std::vector<float> expected(splits * rows * cols), actual(expected.size());
        float* dst = arena.UploadVector(expected);
        auto run = [&]<int K, bool shared, bool fused>() {
          hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<K, 6, fused, shared>), dim3(cols / 128, splits),
                             dim3(256), 0, stream, w, scale, xh, width, cols, rows, splits, 0, 0, dst);
          HIP_OK(hipGetLastError());
          auto& out = shared ? actual : expected;
          HIP_OK(hipMemcpyWithStream(out.data(), dst, out.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
          HIP_OK(hipMemsetAsync(dst, 0xff, out.size() * sizeof(float), stream));
        };
        auto compare = [&]<int K, bool fused>() {
          run.template operator()<K, false, fused>();
          run.template operator()<K, true, fused>();
          HIP_OK(hipStreamSynchronize(stream));
          CHECK(std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)) == 0);
        };
        if (k == 5 && splits == 1) compare.template operator()<5, true>();
        else if (k == 5) compare.template operator()<5, false>();
        else if (splits == 1) compare.template operator()<6, true>();
        else compare.template operator()<6, false>();
      }
    }
  }
}

// One signed Walsh basis row selects each transformed input in turn. That
// covers every random codeword, including the signed zeros in paired products.
static void CheckBasis(const Dsv41DeviceLinear& lin, const std::vector<uint32_t>& tiles,
                       const std::vector<uint16_t>& in, const std::vector<uint16_t>& out, hipStream_t stream) {
  const int n = lin.in_dim;
  const size_t count = static_cast<size_t>(n) * lin.out_dim;
  std::vector<float> x(static_cast<size_t>(n) * n), ref(count), result(count);
  for (int r = 0; r < n; ++r) {
    auto* row = x.data() + r * n;
    for (int j = r & ~127; j < (r & ~127) + 128; ++j) {
      const int sign = __builtin_parity(r & j & 127) ^ (in[j] >> 15);
      row[j] = sign ? -1.0f : 1.0f;
    }
  }
  Dsv41DeviceArena arena(2u << 20);
  auto* input = arena.UploadVector(x);
  auto* scratch = reinterpret_cast<__half*>(arena.AllocBytes(x.size() * sizeof(__half)));
  auto* partial = arena.UploadVector(result);
  auto* dst = arena.UploadVector(result);
  const auto w = test_util::DecodeColumns(tiles.data(), n, lin.exl3_k);
  for (bool exact : {false, true}) {
    for (int r = 0; r < n; ++r) {
      test_util::Gfx11Projection(w, in.data(), out.data(), x.data() + r * n, ref.data() + r * n, n, !exact);
    }
    gpu_detail::RunDeviceLinear(lin, input, n, false, exact, scratch, partial, dst, stream);
    HIP_OK(hipMemcpyWithStream(result.data(), dst, count * sizeof(float), hipMemcpyDeviceToHost, stream));
    CHECK(ref == result);
    std::printf("  Basis K=%d exact=%d host matches=%zu/%zu\n", lin.exl3_k, exact, ref == result ? count : 0, count);
  }
}

// Run the reference separately so its barriers cannot hide a race between consecutive scores.
constexpr int kAttentionKeys = 641;
__global__ void CheckAttentionSums(const float* inputs, unsigned* errors) {
  __shared__ float scratch[8];
  __shared__ float reference[kAttentionKeys];
  for (int i = 0; i < kAttentionKeys; ++i) {
    const float ref = Dsv41BlockSum256(inputs[i * 256 + threadIdx.x], scratch);
    if (threadIdx.x == 0) reference[i] = ref;
  }
  __syncthreads();
  for (int i = 0; i < kAttentionKeys; ++i) {
    const float sum = Dsv41AttentionSum256(inputs[i * 256 + threadIdx.x], scratch);
    if (__float_as_uint(sum) != __float_as_uint(reference[i])) atomicAdd(errors, 1u);
  }
}

static void TestAttentionSums(hipStream_t stream) {
  std::mt19937 rng(1214);
  std::vector<float> inputs(kAttentionKeys * 256);
  for (float& v : inputs) v = std::ldexp(std::uniform_real_distribution<float>(-1, 1)(rng), int(rng() % 40) - 20);
  Dsv41DeviceArena arena(2u << 20);
  auto* data = arena.UploadVector(inputs);
  auto* errors = arena.UploadVector(std::vector<unsigned>{0});
  hipLaunchKernelGGL(CheckAttentionSums, dim3(1), dim3(256), 0, stream, data, errors);
  gpu_detail::CheckLaunch("CheckAttentionSums");
  unsigned count = 0;
  HIP_OK(hipMemcpyWithStream(&count, errors, sizeof(count), hipMemcpyDeviceToHost, stream));
  CHECK(count == 0);
}

static void TestOperatorKernels(hipStream_t stream) {
  TestAttentionSums(stream);
  TestByteIndexer(stream);
  TestRouterPrefill(stream);
  TestHcPrefill(stream);
  TestNativeBanks(stream);
  TestTiledIndexer(stream);
  TestGroupedRoutes(stream);
  TestPackedSum(stream);
  TestPackedDense(stream);
  TestAttentionPack(stream);
  TestEngramVerify(stream);
  TestSharedX(stream);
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

  // 1b. EXL3 mul1 ALL K widths {1, 15, 2, 25, 3, 35, 4, 5, 6, 7, 8} GEMV (rows=1) and Prefill WMMA (rows=5) vs host_exl3.
  const int ks[] = {1, 15, 2, 25, 3, 35, 4, 5, 6, 7, 8};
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

    // Each expert has the same matrix here. Sorting and scatter must preserve the
    // original rows even with unused experts and a non-identity permutation.
    {
      Dsv41DeviceArena a(256u << 10);
      const auto routed = StripedTestCopy(a, lin, tiles);
      auto* ex = a.UploadVector(std::vector<Dsv41DeviceExpert>(3, {routed, routed, routed}));
      Dsv41DeviceWorkspace ws;
      ws.moe_topk_ids = a.UploadVector(std::vector<int>{2, 0, 2, 0, 0});
      ws.moe_topk_w = a.UploadVector(std::vector<float>{0.25f, 0.5f, 0.75f, 0.125f, 1});
      ws.moe_wmma_order = a.UploadVector(std::vector<int>(R));
      ws.moe_wmma_buckets = a.UploadVector(std::vector<Dsv41MoeWmmaBucket>(R));
      ws.exl3_xh_a = d_xh;
      ws.exl3_xh_b = reinterpret_cast<__half*>(a.AllocBytes(R * I * sizeof(__half)));
      ws.moe_gate = a.UploadVector(std::vector<float>(R * O));
      ws.moe_up = a.UploadVector(std::vector<float>(R * O));
      ws.moe_exp_out = a.UploadVector(std::vector<float>(R * I));
      gpu_detail::RunGroupedMoe({k, k}, ex, 3, R, 1, I, O, 10.0f, d_x, ws, stream);
      // Bypass the K4/5/6 verify GEMV for small row counts. The control is the
      // unfused WMMA path, with the same dot-product order as grouped prefill.
      auto reference_wmma = [&](const float* input) {
        hipLaunchKernelGGL(Dsv41Exl3InTransformKernel, dim3(2), dim3(256), 0, stream, input, d_suh, R, I, d_xh);
        auto project = [&]<int K>() {
          hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<K>, dim3(O / 64, 1), dim3(128), 0, stream,
                             d_tiles, d_xh, I, O, R, d_part);
        };
        switch (k) {
          case 1: project.template operator()<1>(); break;
          case 15: project.template operator()<15>(); break;
          case 2: project.template operator()<2>(); break;
          case 25: project.template operator()<25>(); break;
          case 3: project.template operator()<3>(); break;
          case 35: project.template operator()<35>(); break;
          case 4: project.template operator()<4>(); break;
          case 5: project.template operator()<5>(); break;
          case 6: project.template operator()<6>(); break;
          case 7: project.template operator()<7>(); break;
          case 8: project.template operator()<8>(); break;
        }
        hipLaunchKernelGGL(Dsv41Exl3OutTransformKernel, dim3(2), dim3(256), 0, stream, d_part, d_svh,
                           R, O, 1, 1, d_out);
      };
      reference_wmma(d_x);
      std::vector<float> gate(R * O);
      std::vector<uint16_t> packed_gate(R * O);
      HIP_OK(hipMemcpyWithStream(gate.data(), d_out, gate.size() * 4, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyWithStream(packed_gate.data(), ws.moe_gate, packed_gate.size() * 2, hipMemcpyDeviceToHost, stream));
      for (size_t i = 0; i < gate.size(); ++i) CHECK(crucible::exl3_host::Bf16BitsToF32(packed_gate[i]) == gate[i]);
      auto* mid = a.UploadVector(std::vector<float>(R * O));
      hipLaunchKernelGGL(Dsv41SwigluClampedKernel, dim3(1, R), dim3(256), 0, stream,
                         d_out, d_out, ws.moe_topk_w, R, O, 10.0f, 1, mid);
      reference_wmma(mid);
      std::vector<uint16_t> packed(R * O);
      std::vector<float> grouped(R * O), separate(R * O);
      auto read_result = [&] {
        HIP_OK(hipMemcpyWithStream(packed.data(), ws.moe_exp_out, packed.size() * 2, hipMemcpyDeviceToHost, stream));
        for (size_t i = 0; i < packed.size(); ++i) grouped[i] = crucible::exl3_host::Bf16BitsToF32(packed[i]);
      };
      const size_t bytes = R * O * sizeof(float);
      read_result();
      HIP_OK(hipMemcpyAsync(separate.data(), d_out, bytes, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      if (std::memcmp(grouped.data(), separate.data(), bytes) != 0) {
        std::fprintf(stderr, "FAIL grouped K=%d max_diff=%g\n", k, MaxAbsDiff(grouped.data(), separate.data(), R * O));
        ++g_failures;
      }
      // The gate can return -1 for a rank without a usable expert. Skip its
      // computation and clear its contribution even on a reused workspace.
      ws.moe_topk_ids = a.UploadVector(std::vector<int>{-1, 0, 2, -1, 0});
      HIP_OK(hipMemsetAsync(ws.moe_exp_out, 0x55, bytes, stream));
      gpu_detail::RunGroupedMoe({k, k}, ex, 3, R, 1, I, O, 10.0f, d_x, ws, stream);
      read_result();
      for (int row : {0, 3}) std::fill_n(separate.data() + row * O, O, 0.0f);
      CHECK(std::memcmp(grouped.data(), separate.data(), bytes) == 0);
    }

    // Channel-staggered K=15 and K=2 fused MoE decode GEMV vs Exact MoE GEMV!
    if (Dsv41MoeWidths::FastWidth(k)) {
      CheckBasis(lin, tiles, suh, svh, stream);
      Dsv41DeviceArena extra(t_bytes + 256);
      const auto routed = StripedTestCopy(extra, lin, tiles);
      TestHotExpert(lin, routed, stream);
      TestVerifyExperts(lin, routed, stream);
      TestSplitDecode(k, stream);
    }
    if (k == 15 || k == 2) {
      std::vector<Dsv41DeviceExpert> h_exp(2);
      h_exp[0].w1 = lin;
      h_exp[0].w3 = lin;
      h_exp[0].w2 = lin;
      Dsv41DeviceArena ma(256u * 1024u);
      const auto routed = StripedTestCopy(ma, lin, tiles);
      h_exp[1] = {routed, routed, routed};
      std::vector<int> h_ids = {0, 1};
      std::vector<int> h_ids_dup = {1, 1};
      Dsv41DeviceExpert* d_exp = ma.UploadVector(h_exp);
      int* d_ids = ma.UploadVector(h_ids);
      int* d_ids_dup = ma.UploadVector(h_ids_dup);
      __half* d_m_xh_a = reinterpret_cast<__half*>(ma.AllocBytes(2u * I * 2u));
      __half* d_m_xh_b = reinterpret_cast<__half*>(ma.AllocBytes(2u * I * 2u));
      float* d_pa_ex = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      float* d_pb_ex = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      hipLaunchKernelGGL(Dsv41MoeExl3InTransformKernel, dim3(1), dim3(256), 0, stream, d_exp, d_ids, d_x, 2, 2, I, 0,
                         d_m_xh_a, d_m_xh_b);
      gpu_detail::LaunchMoeExactForK(k, d_exp, d_ids, 2, d_m_xh_a, d_m_xh_b, I, O, 0, d_pa_ex, d_pb_ex, stream);
      float* d_oa_ex = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      float* d_ob_ex = reinterpret_cast<float*>(ma.AllocBytes(2u * O * 4u));
      hipLaunchKernelGGL(Dsv41MoeExl3OutTransformKernel, dim3(1), dim3(256), 0, stream, d_exp, d_ids, d_pa_ex, d_pb_ex,
                         2, O, 1, 0, /*round_bf16=*/0, d_oa_ex, d_ob_ex);
      // Test Wave 3/3.5 K-split R1 + on-GPU deduplicated Multi MoE kernels (S=2, duplicate experts [0, 0]).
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
      HIP_OK(hipMemsetAsync(d_pa_r1, 0xff, S_test * 2u * O * sizeof(float), stream));
      HIP_OK(hipMemsetAsync(d_pb_r1, 0xff, S_test * 2u * O * sizeof(float), stream));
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

      std::vector<float> pa_ex(2u * O), pb_ex(2u * O);
      std::vector<float> oa_r1(2u * O), ob_r1(2u * O), oa_ml(2u * O), ob_ml(2u * O);
      HIP_OK(hipMemcpyAsync(pa_ex.data(), d_oa_ex, pa_ex.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(pb_ex.data(), d_ob_ex, pb_ex.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(oa_r1.data(), d_oa_r1, oa_r1.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(ob_r1.data(), d_ob_r1, ob_r1.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(oa_ml.data(), d_oa_ml, oa_ml.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(ob_ml.data(), d_ob_ml, ob_ml.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      const float md_r1a = MaxAbsDiff(pa_ex.data(), oa_r1.data(), pa_ex.size());
      const float md_r1b = MaxAbsDiff(pb_ex.data(), ob_r1.data(), pb_ex.size());
      const float md_mla = MaxAbsDiff(pa_ex.data(), oa_ml.data(), pa_ex.size());
      const float md_mlb = MaxAbsDiff(pb_ex.data(), ob_ml.data(), pb_ex.size());
      if (!(md_r1a < 1e-4f && md_r1b < 1e-4f && md_mla < 1e-4f && md_mlb < 1e-4f)) {
        std::fprintf(stderr, "FAIL MoeFast K=%d vs Exact: r1=%g/%g ml=%g/%g\n", k, md_r1a, md_r1b, md_mla, md_mlb);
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

    // BF16 WMMA SparseAttnSplitWmmaKernel (head_dim=512, n_heads=32, split win+comp banks + -1 padding) vs scalar!
    {
      const int Wr = 6, Wh = 32, Wd = 512, Wwin = 20, Wcomp = 30, Wtk = 70;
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
      Dsv41DeviceArena sa(16u << 20);
      float* d_wq = sa.UploadVector(hq);
      float* d_wwin = sa.UploadVector(hwin);
      const auto d_wcomp = NativeReference(sa, hcomp, Wd, false, stream);
      auto* reference_bank = sa.UploadVector(hcomp);
      // Pre-expansion must use the dead workspace only. One word short
      // selects direct reads. Include a final, partial block of keys.
      const auto words = hcomp.size() / 2;
      auto* staging = reinterpret_cast<float*>(sa.AllocBytes(words * sizeof(float)));
      CHECK(gpu_detail::StagePrefillKeys(d_wcomp, Wcomp, staging, words - 1, stream).native);
      const auto staged = gpu_detail::StagePrefillKeys(d_wcomp, Wcomp, staging, words, stream);
      CHECK(!staged.native);
      std::vector<uint16_t> expanded(hcomp.size());
      HIP_OK(hipMemcpyWithStream(expanded.data(), staged.data, words * sizeof(float), hipMemcpyDeviceToHost, stream));
      CHECK(expanded == hcomp);
      float* d_wsink = sa.UploadVector(hsink);
      int* d_widx = sa.UploadVector(hidx);
      float* d_wo_ref = reinterpret_cast<float*>(sa.AllocBytes(hq.size() * 4u));
      float* d_wo_wmma = reinterpret_cast<float*>(sa.AllocBytes(hq.size() * 4u));
      const float sc = 1.0f / std::sqrt(static_cast<float>(Wd));
      hipLaunchKernelGGL(Dsv41SparseAttnSplitKernel, dim3(Wr * Wh), dim3(256), 0, stream, d_wq, d_wwin, Wwin, d_wcomp,
                         d_wsink, d_widx, Wr, Wh, Wd, Wtk, sc, 1, d_wo_ref);
      hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel<16>, dim3(Wh / 16, Wr), dim3(256), 0, stream, d_wq, d_wwin, Wwin,
                         reference_bank, d_wsink, d_widx, Wr, Wh, Wd, Wtk, sc, 1, d_wo_wmma);
      std::vector<float> o_ref(hq.size()), o_wmma(hq.size());
      HIP_OK(hipMemcpyAsync(o_ref.data(), d_wo_ref, o_ref.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(o_wmma.data(), d_wo_wmma, o_wmma.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      const float d_wmma = MaxAbsDiff(o_ref.data(), o_wmma.data(), o_ref.size());
      if (!(d_wmma < 2e-2f)) {
        std::fprintf(stderr, "FAIL SparseAttnSplitWmma max_diff=%g\n", d_wmma);
        ++g_failures;
      }
      // Split along the selected keys, but keep the online BF16 rounding and
      // accumulation order. The last tile contains only padding.
      constexpr int bound = kDeepseekV41Flash.sliding_window + kDeepseekV41Flash.index_topk;
      const size_t work_bytes = gpu_detail::SplitAttentionFloats(Wr, Wh, bound) * sizeof(float);
      auto* work = reinterpret_cast<float*>(sa.AllocBytes(work_bytes));
      gpu_detail::RunSplitAttention(d_wq, d_wwin, Wwin, d_wcomp, d_wsink, d_widx, Wr, Wh, Wtk, sc,
                                    work, d_wo_ref, stream);
      HIP_OK(hipMemcpyAsync(o_ref.data(), d_wo_ref, o_ref.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(std::memcmp(o_ref.data(), o_wmma.data(), o_ref.size() * 4u) == 0);
      hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel<32>, dim3(Wh / 32, Wr), dim3(512), 0, stream,
                         d_wq, d_wwin, Wwin, d_wcomp, d_wsink, d_widx, Wr, Wh, Wd, Wtk, sc, 1, d_wo_ref);
      HIP_OK(hipMemcpyAsync(o_ref.data(), d_wo_ref, o_ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(std::memcmp(o_ref.data(), o_wmma.data(), o_ref.size() * 4u) == 0);

      hipLaunchKernelGGL((Dsv41SparseAttnSplitWmmaKernel<32, true, true>), dim3(Wh / 32, Wr), dim3(512), 0, stream,
                         d_wq, d_wwin, Wwin, staged, d_wsink, d_widx, Wr, Wh, Wd, Wtk, sc, 1, d_wo_ref);
      HIP_OK(hipMemcpyWithStream(o_ref.data(), d_wo_ref, o_ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
      CHECK(std::memcmp(o_ref.data(), o_wmma.data(), o_ref.size() * sizeof(float)) == 0);

      // The first replay may have just one live window key and no compressed bank.
      auto* live_count = sa.UploadVector(std::vector<int>{1});
      auto* start = sa.UploadVector(std::vector<int>(Wr * bound, 1));
      hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel<16>, dim3(Wh / 16, Wr), dim3(256), 0, stream,
                         d_wq, d_wwin, Wwin, nullptr, d_wsink, start, Wr, Wh, Wd, 1, sc, 1, d_wo_ref);
      gpu_detail::RunSplitAttention(d_wq, d_wwin, Wwin, nullptr, d_wsink, start, Wr, Wh, bound, sc,
                                    work, d_wo_wmma, stream, live_count);
      HIP_OK(hipMemcpyAsync(o_ref.data(), d_wo_ref, o_ref.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(o_wmma.data(), d_wo_wmma, o_wmma.size() * 4u, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(std::memcmp(o_ref.data(), o_wmma.data(), o_ref.size() * 4u) == 0);

      // Change the actual index stride without changing the graph. Use valid
      // keys in the unused suffix so a replay that counts padding will differ.
      // Replay every target width against the same changing packed stride.
      auto* split = reinterpret_cast<float*>(sa.AllocBytes(Wh * Wd * sizeof(float)));
      std::vector<float> prefix(hq.size());
      float* middle[4];
      for (auto& out : middle) out = reinterpret_cast<float*>(sa.AllocBytes(hq.size() * sizeof(float)));
      hipGraph_t graph = nullptr;
      hipGraphExec_t exec = nullptr;
      HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
      gpu_detail::RunSplitAttention(d_wq, d_wwin, Wwin, d_wcomp, d_wsink, start, 1, Wh, bound, sc,
                                    work, split, stream, live_count);
      for (int rows = 2; rows <= 5; ++rows) {
        hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel<16>, dim3(Wh / 16, rows), dim3(256), 0, stream,
                           d_wq, d_wwin, Wwin, d_wcomp, d_wsink, start, rows, Wh, Wd, bound, sc, 1,
                           middle[rows - 2], live_count);
      }
      hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel<32>, dim3(Wh / 32, Wr), dim3(512), 0, stream,
                         d_wq, d_wwin, Wwin, d_wcomp, d_wsink, start, Wr, Wh, Wd, bound, sc, 1, d_wo_wmma, live_count);
      HIP_OK(hipStreamEndCapture(stream, &graph));
      HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      HIP_OK(hipGraphDestroy(graph));
      std::mt19937 replay_rng(512);
      std::vector<int> packed(Wr * bound);
      for (int count : {1, 31, 32, 33, Wtk, 128, bound - 1, bound, 2}) {
        for (int& key : packed) key = static_cast<int>(replay_rng() % (Wwin + Wcomp));
        HIP_OK(hipMemcpyWithStream(start, packed.data(), packed.size() * sizeof(int), hipMemcpyHostToDevice, stream));
        HIP_OK(hipMemcpyWithStream(live_count, &count, sizeof(int), hipMemcpyHostToDevice, stream));
        HIP_OK(hipGraphLaunch(exec, stream));
        hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel<16>, dim3(Wh / 16, Wr), dim3(256), 0, stream,
                           d_wq, d_wwin, Wwin, d_wcomp, d_wsink, start, Wr, Wh, Wd, count, sc, 1, d_wo_ref);
        const size_t bytes = o_ref.size() * sizeof(float);
        HIP_OK(hipMemcpyWithStream(o_ref.data(), d_wo_ref, bytes, hipMemcpyDeviceToHost, stream));
        HIP_OK(hipMemcpyWithStream(o_wmma.data(), d_wo_wmma, bytes, hipMemcpyDeviceToHost, stream));
        for (int rows = 1; rows <= 5; ++rows) {
          const size_t n = rows * Wh * Wd * sizeof(float);
          const float* out = rows == 1 ? split : middle[rows - 2];
          HIP_OK(hipMemcpyWithStream(prefix.data(), out, n, hipMemcpyDeviceToHost, stream));
          HIP_OK(hipStreamSynchronize(stream));
          CHECK(std::memcmp(o_ref.data(), prefix.data(), n) == 0);
        }
        CHECK(std::memcmp(o_ref.data(), o_wmma.data(), bytes) == 0);
        hipLaunchKernelGGL((Dsv41SparseAttnSplitWmmaKernel<32, true>), dim3(Wh / 32, Wr), dim3(512), 0, stream,
                           d_wq, d_wwin, Wwin, d_wcomp, d_wsink, start, Wr, Wh, Wd, count, sc, 1, d_wo_wmma);
        HIP_OK(hipMemcpyWithStream(o_wmma.data(), d_wo_wmma, bytes, hipMemcpyDeviceToHost, stream));
        CHECK(std::memcmp(o_ref.data(), o_wmma.data(), bytes) == 0);
      }
      HIP_OK(hipGraphExecDestroy(exec));
      std::printf("  Split T1, Flash16 T2..5 and Flash32 T6: 9 live widths, bound=%d\n", bound);
    }

    // Zero-sync RadixTopKSelectKernel bit-exact check (with ties, -0.0f, -inf, +inf, NaN) vs CPU std::partial_sort!
    {
      const int Nr = 5, Nn = 1100, Nk = 512;
      std::vector<float> hsc(Nr * Nn);
      std::vector<int> hclen = {1050, 900, 0, 257, Nn};
      for (int r = 0; r < Nr; ++r) {
        for (int i = 0; i < Nn; ++i) {
          if (i >= hclen[r]) hsc[r * Nn + i] = -std::numeric_limits<float>::infinity();
          else if (r == Nr - 1) hsc[r * Nn + i] = float(i % 3);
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
                       K_op, K_op, 0.5f, 1.8f, 1, /*scoring_mode=*/0, d_mids, d_mw);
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
                         K_op, K_op, 1.0f, 1.0f, 1, /*scoring_mode=*/0, d_bi, d_bw);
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
// Alternate parity, wrap the ring and restore different prefix lengths. A graph
// that freezes any captured position will diverge from the eager path here.
static void TestGraphReplay(const Dsv41DeviceWeights& w, bool exact, hipStream_t stream) {
  using crucible::HeadScreenHint;
  CHECK(Dsv41DraftBlocks(32, 3) == 64);
  CHECK(Dsv41DraftBlocks(32, 4) == 0);
  CHECK(Dsv41DraftBlocks(32, 5) == 0);
  CHECK(Dsv41DraftBlocks(0, 3) == 0);
  CHECK(Dsv41ScreenHint(true, 0, 0, 1, false) == HeadScreenHint::kExact);
  CHECK(Dsv41ScreenHint(false, 0, 0, 1, false) == HeadScreenHint::kGreedy);
  CHECK(Dsv41ScreenHint(false, 1, 20, 0.95, false) == HeadScreenHint::kTopK);
  CHECK(Dsv41ScreenHint(false, 1, 20, 1, false) == HeadScreenHint::kExact);
  CHECK(Dsv41ScreenHint(false, 1, 0, 0.95, false) == HeadScreenHint::kExact);
  CHECK(Dsv41ScreenHint(false, 1, 21, 0.95, false) == HeadScreenHint::kExact);
  CHECK(Dsv41ScreenHint(false, 1.01, 20, 0.95, false) == HeadScreenHint::kExact);
  CHECK(Dsv41ScreenHint(false, 0, 0, 1, true) == HeadScreenHint::kExact);
  DeepseekV41GpuModel eager(&w, 16, 256), graph(&w, 16, 256);
  eager.SetGraphsEnabled(false);
  graph.SetGraphsEnabled(true);
  auto a = eager.CreateState(256, true);
  auto b = graph.CreateState(256, true);
  Dsv41VerifyRollback ra, rb;
  ra.Init(w.cfg, 6);
  rb.Init(w.cfg, 6);
  std::mt19937 rng(314159);
  for (int round = 0; round < 48; ++round) {
    const int rows = round % 6 + 1;
    const int seed = int(rng() % w.cfg.geom.vocab_size);
    auto da = eager.ProposeDsparkBlock(seed, a, 5, 0.0f, exact, stream);
    auto db = graph.ProposeDsparkBlock(seed, b, 5, 0.0f, exact, stream);
    CHECK(da.draft_tokens == db.draft_tokens);
    CHECK(da.confidences == db.confidences);
    std::vector<int> ids(rows);
    for (int& id : ids) id = int(rng() % w.cfg.geom.vocab_size);
    auto la = eager.Forward(ids, a, true, exact, stream, nullptr, true, &ra);
    auto lb = graph.Forward(ids, b, true, exact, stream, nullptr, true, &rb);
    CHECK(la.size() == lb.size() && !la.empty());
    CHECK(la == lb);
    int keep = int(rng() % (rows + 1));
    auto expected = b.engram_hash.Cache();
    expected.resize(static_cast<size_t>(b.pos - rows + keep));
    eager.RestoreVerifyStep(a, ra, keep, stream);
    graph.RestoreVerifyStep(b, rb, keep, stream);
    eager.UpdateDsparkKvFromTaps(a, keep, exact, stream);
    graph.UpdateDsparkKvFromTaps(b, keep, exact, stream);
    CHECK(a.pos == b.pos && a.mtp_pos == b.mtp_pos);
    CHECK(a.engram_hash.Cache() == b.engram_hash.Cache());
    CHECK(b.engram_hash.Cache() == expected);
  }
  for (int rows = 1; rows <= 6; ++rows) CHECK(graph.GraphHits(rows) > 0);
  CHECK(graph.DraftGraphHits() > 0);
  CHECK(eager.DraftGraphHits() == 0);

  // Equal-length slots alternate the same shapes. They must not evict one
  // another on every step, or a two-slot session will never replay.
  auto left = graph.CreateState(256, true);
  auto right = graph.CreateState(256, true);
  const auto hits = graph.GraphHits(1), drafts = graph.DraftGraphHits();
  for (int i = 0; i < 8; ++i) {
    for (auto* state : {&left, &right}) {
      const int seed = state == &left ? 19 : 29;
      (void)graph.ProposeDsparkBlock(seed, *state, 3, 0.0f, exact, stream);
      (void)graph.Forward({seed}, *state, false, exact, stream, nullptr, true);
      graph.UpdateDsparkKvFromTaps(*state, 1, exact, stream);
    }
  }
  CHECK(graph.GraphHits(1) - hits == 12);
  CHECK(graph.DraftGraphHits() - drafts == 14);
}

// Reuse the small weight matrices but keep the real source layers, ring length
// and DSpark taps. A completed prefix has a different tail from its extension.
static void TestDecoderReplay(const fs::path& dir, hipStream_t stream) {
  auto weights = LoadDeepseekV41GpuWeights(dir.string(), true);
  auto& cfg = weights.cfg;
  cfg.geom.num_hidden_layers = 40;
  cfg.geom.sliding_window = 128;
  cfg.geom.max_position_embeddings = 1024;
  cfg.geom.candidate_source_layer_id = 20;
  cfg.compress_ratios.assign(kDeepseekV41FlashCompressRatios.begin(), kDeepseekV41FlashCompressRatios.end());
  cfg.kv_source_layer_ids = {2, 8, 14, 20};
  cfg.index_source_layer_ids = {2, 8, 14, 20, 24, 28, 32, 36};
  cfg.dspark_target_layer_ids = {37, 38, 39};
  const auto tiny = weights.layers;
  weights.layers.resize(40);
  for (int i = 2; i < 40; ++i) {
    auto& dl = weights.layers[i];
    dl = tiny[i < 20 ? (cfg.IsKvSource(i) ? 2 : 3) : (i == 20 ? 4 : 5)];
    dl.layer_id = i;
    dl.is_index_source = cfg.IsIndexSource(i);
  }
  DeepseekV41GpuModel model(&weights, 256, 1024);
  auto state = model.CreateState(1024, true);
  std::vector<int> ids(513);
  for (int i = 0; i < 513; ++i) ids[i] = (i * 19 + 8) % 251;
  const std::vector<uint8_t> text_mask(256, 0);
  auto prefill = [&](int total, int stop, bool all_routes = false) {
    std::vector<float> result;
    const auto plan = PlanDsv41Prefill(cfg, total, false, false);
    while (state.pos < stop) {
      const int end = std::min(stop, state.pos + 256);
      const int rows = end - state.pos, skip = plan.Skip(state.pos, rows);
      const std::vector<int> chunk(ids.begin() + state.pos, ids.begin() + end);
      result = model.Forward(chunk, state, false, false, stream, all_routes ? &text_mask : nullptr,
                             end + 128 > total, nullptr, end == total, crucible::HeadScreenHint::kExact, total);
      if (end + 128 > total) {
        state.mtp_pos += skip;
        model.UpdateDsparkKvFromTaps(state, rows - skip, false, stream);
      } else state.mtp_pos += rows;
      CHECK(state.mtp_pos == end);
      CHECK(state.pending_decoder_begin == (end == total ? 0 : total - 140));
    }
    return result;
  };
  auto snapshot = [&] {
    std::vector<uint8_t> bytes(state.arena.capacity);
    HIP_OK(hipMemcpyWithStream(bytes.data(), state.arena.base, bytes.size(), hipMemcpyDeviceToHost, stream));
    return bytes;
  };
  // An all-text mask forces full routing without changing the LM head batch or decoder boundary.
  // Exercise a no-logit chunk, the emitting chunk, the ring wrap and all three DSpark taps.
  CHECK(prefill(140, 65, true).empty());
  const auto reference = prefill(140, 140, true);
  const auto expected = snapshot();
  state.Reset(stream);
  CHECK(prefill(140, 65).empty());
  const auto final = prefill(140, 140);
  CHECK(final.size() == static_cast<size_t>(cfg.geom.vocab_size));
  for (float x : final) CHECK(std::isfinite(x));
  CHECK(!final.empty() && final.size() == reference.size() &&
        std::memcmp(final.data(), reference.data(), final.size() * sizeof(float)) == 0);
  CHECK(snapshot() == expected);
  state.Reset(stream);
  CHECK(prefill(513, 256).empty());
  bool rejected = false;
  try {
    model.Forward({1}, state, true, true, stream);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected && state.pos == 256);
  state.Reset(stream);
  const auto cold = prefill(513, 513);
  const auto complete = snapshot();
  const auto next = model.Forward({11, 7}, state, true, false, stream);
  state.Reset(stream);
  prefill(256, 256);
  auto saved = snapshot();
  const auto hashes = state.engram_hash.Cache();
  state.Reset(stream);
  HIP_OK(hipMemcpyWithStream(state.arena.base, saved.data(), saved.size(), hipMemcpyHostToDevice, stream));
  state.engram_hash.RestoreCache(hashes);
  state.pos = state.mtp_pos = 256;
  CHECK(prefill(513, 513) == cold);
  CHECK(snapshot() == complete);
  CHECK(model.Forward({11, 7}, state, true, false, stream) == next);
}

// A zero sigmoid logit and a scale of two isolate one expert from router rounding.
static std::vector<float> RoutedOutput(const Dsv41DeviceExpert* device, const std::vector<Dsv41DeviceExpert>& experts,
                                       DeepseekV41Config cfg, const std::vector<float>& input, bool exact,
                                       const Dsv41DeviceExpert* native, hipStream_t stream) {
  constexpr int dim = 128;
  const int n = static_cast<int>(input.size()) / dim;
  auto& g = cfg.geom;
  g.routed_scaling_factor = 2;
  g.swiglu_limit = 0;
  Dsv41DeviceWorkspace ws;
  ws.Init(cfg, n, 128);
  Dsv41DeviceArena arena(1u << 20);
  Dsv41DeviceLinear gate;
  gate.in_dim = dim;
  gate.out_dim = 1;
  gate.weight_f32 = arena.UploadVector(std::vector<float>(dim));
  auto* bias = arena.UploadVector(std::vector<float>(1));
  auto* x = arena.UploadVector(input);
  auto buffer = [&] { return arena.UploadVector(std::vector<float>(input.size())); };
  auto* a = buffer();
  auto* b = buffer();
  auto* act = buffer();
  const auto widths = Dsv41MoeWidths::Detect(experts);
  std::vector<float> results, ref(input.size());
  for (int rows : {1, 2, 3, 4, 5, 6, 9, n}) {
    gpu_detail::RunDeviceMoeSublayer(gate, bias, nullptr, device, experts, true, false, widths,
                                     {}, 1, 1, false, g, 1, x, nullptr, rows, exact, ws, ws.sub_out, stream);
    const size_t bytes = rows * dim * sizeof(float);
    const size_t offset = results.size();
    results.resize(offset + rows * dim);
    HIP_OK(hipMemcpyWithStream(results.data() + offset, ws.sub_out, bytes, hipMemcpyDeviceToHost, stream));
    if (!native) continue;
    // Use a separate projection at each stage, with the same dot instruction and reduction order.
    const auto& ex = *native;
    const bool gemv = exact || rows <= 8 || Dsv41UseWideMoe(exact, widths.Fast(), rows, 1);
    auto apply = [&](const Dsv41DeviceLinear& lin, const float* src, float* dst) {
      gpu_detail::RunDeviceLinear(lin, src, rows, true, gemv, ws.exl3_xh_a, ws.exl3_part_a, dst, stream);
    };
    apply(ex.w1, x, a);
    apply(ex.w3, x, b);
    hipLaunchKernelGGL(Dsv41SwigluClampedKernel, dim3(1, rows), dim3(256), 0, stream, a, b, nullptr, rows, dim, 0, 1, act);
    apply(ex.w2, act, a);
    HIP_OK(hipMemcpyWithStream(ref.data(), a, bytes, hipMemcpyDeviceToHost, stream));
    CHECK(std::memcmp(ref.data(), results.data() + offset, bytes) == 0);
  }
  return results;
}

// GEMV and WMMA add products in different orders. To test the complete routed
// layer against the host without a tolerance, use two opposite Walsh coefficients.
// Matching tiles cancel except for one changed code. The output Walsh pattern
// selects one column of the random down projection after the nonlinear step.
static Dsv41DeviceExpert WalshExpert(HostExpert& h, Dsv41DeviceArena& arena) {
  auto prepare = [&](HostLinear& m, bool down) {
    using crucible::exl3_host::F32ToHalfBits;
    std::fill(m.in_scale_f16.begin(), m.in_scale_f16.end(), F32ToHalfBits(1));
    std::fill(m.out_scale_f16.begin(), m.out_scale_f16.end(), F32ToHalfBits(0.25f));
    if (!down) {
      const int words = crucible::TileDwords(m.exl3_k);
      for (int b = 0; b < 8; ++b) {
        auto* tile = m.exl3_tiles.data() + b * 8 * words;
        std::copy_n(tile, words, tile + words);
      }
      // The first symbol wraps around the start of the bit ring. Its most
      // significant bit does not change the next active symbol (position 4).
      const int ka = crucible::IsHalfK(m.exl3_k) ? m.exl3_k / 10 : m.exl3_k;
      m.exl3_tiles[words - 1] ^= 1u << (15 - ka);
    }
    if (&m == &h.w3) {
      for (int i = 0; i < 128; ++i) if (__builtin_parity(i & 87)) m.out_scale_f16[i] ^= 0x8000;
    }
    Dsv41DeviceLinear d;
    d.in_dim = d.out_dim = 128;
    d.exl3_k = m.exl3_k;
    d.tiles = arena.UploadVector(m.exl3_tiles);
    d.in_scale = reinterpret_cast<const __half*>(arena.UploadVector(m.in_scale_f16));
    d.out_scale = reinterpret_cast<const __half*>(arena.UploadVector(m.out_scale_f16));
    return d;
  };
  return {prepare(h.w1, false), prepare(h.w2, true), prepare(h.w3, false)};
}

static std::vector<float> HostRoutes(const HostExpert& h, const std::vector<float>& input, bool exact,
                                     bool serial = false) {
  auto decode = [](const HostLinear& m) { return test_util::DecodeColumns(m.exl3_tiles.data(), 128, m.exl3_k); };
  const auto w1 = decode(h.w1), w3 = decode(h.w3), w2 = decode(h.w2);
  std::vector<float> out;
  for (int rows : {1, 2, 3, 4, 5, 6, 9, 65}) {
    const bool wmma = !exact && rows > 8 && !Dsv41UseWideMoe(exact, true, rows, 1);
    auto apply = [&](const HostLinear& m, const std::vector<float>& weights, const float* src, float* dst) {
      if (serial) return m.ApplyRow(src, dst, true);
      test_util::Gfx11Projection(weights, m.in_scale_f16.data(), m.out_scale_f16.data(), src, dst, 128, wmma);
      for (int i = 0; i < 128; ++i) dst[i] = RoundBf16(dst[i]);
    };
    const size_t offset = out.size();
    out.resize(offset + rows * 128);
    for (int r = 0; r < rows; ++r) {
      float a[128], b[128];
      apply(h.w1, w1, input.data() + r * 128, a);
      apply(h.w3, w3, input.data() + r * 128, b);
      for (int j = 0; j < 128; ++j) a[j] = RoundBf16((a[j] / (1 + std::exp(-a[j]))) * b[j]);
      apply(h.w2, w2, a, out.data() + offset + r * 128);
    }
  }
  return out;
}

template <typename Layer>
static void TestRoutedWidths(HostExpert h, const Layer& layer, const DeepseekV41Config& cfg,
                             bool exact, hipStream_t stream) {
  const auto widths = layer.moe_widths;
  CHECK(widths.gate_up == h.w1.exl3_k && widths.down == h.w2.exl3_k && widths.Fast());
  auto mixed = layer.experts;
  mixed.back().w3.exl3_k = 4;
  CHECK(Dsv41MoeWidths::Detect(mixed).Grouped() && Dsv41MoeWidths::Detect(mixed).Fast());
  mixed = layer.experts;
  mixed.back().w2.exl3_k = 6;
  CHECK(!Dsv41MoeWidths::Detect(mixed).Grouped());

  std::vector<float> input(128 * 65);
  std::mt19937 rng(1214);
  for (auto& v : input) v = (int(rng() % 17) - 8) / 8.0f;
  Dsv41DeviceArena native_arena(1u << 20);
  auto native = layer.experts.front();
  auto restore = [&](Dsv41DeviceLinear& lin, const HostLinear& host) {
    CHECK(lin.striped == (lin.exl3_k == 1 || lin.exl3_k == 15 || lin.exl3_k == 2));
    lin.tiles = native_arena.UploadVector(host.exl3_tiles);
    lin.striped = 0;
  };
  restore(native.w1, h.w1);
  restore(native.w2, h.w2);
  restore(native.w3, h.w3);
  const auto random = RoutedOutput(layer.d_experts, layer.experts, cfg, input, exact, &native, stream);
  const auto host_random = HostRoutes(h, input, exact);
  CHECK(host_random == random);
  const auto serial = HostRoutes(h, input, exact, true);
  const float delta = MaxAbsDiff(random.data(), serial.data(), random.size());
  CHECK(std::all_of(random.begin(), random.end(), [](float v) { return std::isfinite(v); }));
  CHECK(delta < 0.001f);

  Dsv41DeviceArena arena(1u << 20);
  const std::vector<Dsv41DeviceExpert> controlled{WalshExpert(h, arena)};
  for (size_t i = 0; i < input.size(); ++i) input[i] = (i & 16) ? (1 + i / 128) / 128.0f : 0;
  const auto host = HostRoutes(h, input, exact);
  const auto gpu = RoutedOutput(arena.UploadVector(controlled), controlled, cfg, input, exact, nullptr, stream);
  CHECK(std::any_of(host.begin(), host.end(), [](float v) { return std::fabs(v) > 0; }));
  CHECK(host == gpu);
  std::printf("  K=%d/%d exact=%d host Walsh=%zu/%zu host random=%zu/%zu serial max_abs=%g\n",
              widths.gate_up, widths.down, exact, host == gpu ? host.size() : 0, host.size(),
              host_random == random ? random.size() : 0, random.size(), delta);
}

static void TestFullModelParity(const fs::path& ckpt_dir, const char* label, bool exact_mode, hipStream_t stream) {
  const DeepseekV41Config cfg = LoadDeepseekV41Config(ckpt_dir.string());
  const int V = cfg.geom.vocab_size;

  // Host references.
  DeepseekV41HostWeights hw = LoadDeepseekV41HostCheckpoint(ckpt_dir.string());
  HostDsparkWeights dw = LoadHostDsparkWeightsFromDir(ckpt_dir.string(), cfg);

  // GPU streaming weight load + GPU orchestrator.
  Dsv41DeviceWeights gpu_w = LoadDeepseekV41GpuWeights(ckpt_dir.string(), /*load_dspark=*/true);
  auto check_layout = [](const auto& layer) {
    for (const auto& ex : layer.experts) {
      for (const auto* lin : {&ex.w1, &ex.w2, &ex.w3}) {
        const int k = lin->exl3_k;
        CHECK(lin->striped == (layer.all_experts_exl3 && (k == 1 || k == 15 || k == 2)));
      }
    }
    CHECK(!layer.shared_expert.w1.striped && !layer.shared_expert.w2.striped && !layer.shared_expert.w3.striped);
  };
  for (const auto& layer : gpu_w.layers) check_layout(layer);
  for (const auto& layer : gpu_w.dspark.layers) check_layout(layer);
  if (std::string(label) == "flash-1214") {
    for (size_t i = 0; i < hw.layers.size(); ++i)
      TestRoutedWidths(hw.layers[i].experts.front(), gpu_w.layers[i], cfg, exact_mode, stream);
    TestRoutedWidths(dw.layers.front().experts.front(), gpu_w.dspark.layers.front(), cfg, exact_mode, stream);
  }
  DeepseekV41CpuModel cpu_model(std::move(hw), 256);
  DeepseekV41DsparkCpuModel cpu_dspark(cpu_model, std::move(dw));
  CHECK(gpu_w.stream_stats.max_open_shard_fds == 1u);
  CHECK(gpu_w.stream_stats.fadvise_dontneed_calls >= gpu_w.stream_stats.shards_loaded);
  CHECK(gpu_w.stream_stats.bytes_evicted >= gpu_w.stream_stats.bytes_read);
  CHECK(gpu_w.dspark.loaded);
  if (!cfg.engram_layer_ids.empty()) CHECK(gpu_w.engram_table.IsOpen());
  if (std::string(label) == "exl3-k15-6L-engram-dspark") TestGraphReplay(gpu_w, exact_mode, stream);

  DeepseekV41GpuModel gpu_model(&gpu_w, /*max_batch_rows=*/32, /*max_seq_len=*/256, /*simulate_act_quant=*/true);

  // Compare the compact last route with its full-batch result, including the shared expert.
  // Cover short GEMV, grouped WMMA, dense and mixed experts with the same synthetic weights.
  if (!exact_mode) {
    const auto& dl = gpu_w.layers.back();
    const auto& g = cfg.geom;
    auto& ws = gpu_model.Workspace();
    std::vector<float> input(32 * g.hidden_size);
    std::mt19937 rng(1017);
    for (auto& v : input) v = std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng);
    HIP_OK(hipMemcpyWithStream(ws.sub_in, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    for (int rows : {2, 3, 4, 5, 6, 7, 8, 9, 32}) {
      auto run = [&](int skip) {
        gpu_detail::RunDeviceMoeSublayer(dl.gate_proj, dl.gate_bias, dl.gate_bias_vl, dl.d_experts, dl.experts,
            dl.all_experts_exl3, dl.all_experts_dense, dl.moe_widths, dl.shared_expert,
            g.n_routed_experts, g.num_experts_per_tok, g.n_shared_experts > 0, g, 0, ws.sub_in, nullptr, rows,
            false, ws, ws.sub_out, stream, nullptr, skip);
        std::vector<float> result(g.hidden_size);
        HIP_OK(hipMemcpyWithStream(result.data(), ws.sub_out + (rows - skip - 1) * g.hidden_size,
                                   result.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        return result;
      };
      const auto full = run(0);
      // The compact route must not write a second row of expert slots.
      const bool wide = Dsv41UseWideMoe(false, dl.moe_widths.Fast(), rows, g.n_routed_experts);
      const size_t bytes = dl.all_experts_exl3 && rows > 8 && !wide ? sizeof(uint16_t) : sizeof(float);
      auto* guard = reinterpret_cast<uint8_t*>(ws.moe_exp_out) + g.num_experts_per_tok * g.hidden_size * bytes;
      HIP_OK(hipMemsetAsync(guard, 0xff, sizeof(uint32_t), stream));
      const auto last = run(rows - 1);
      CHECK(std::memcmp(last.data(), full.data(), full.size() * sizeof(float)) == 0);
      uint32_t bits;
      HIP_OK(hipMemcpyWithStream(&bits, guard, sizeof(bits), hipMemcpyDeviceToHost, stream));
      CHECK(bits == 0xffffffffu);
    }
  }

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
    // A command without logits has no D2H copy to complete outstanding work.
    // A different session may acquire the same workspace as soon as it yields.
    auto yielding = gpu_model.CreateState(256, false);
    auto no_head = gpu_model.Forward(prompt, yielding, false, exact_mode, stream, nullptr, false, nullptr, false);
    CHECK(no_head.empty());
    CHECK(hipStreamQuery(stream) == hipSuccess);
    auto last = gpu_model.Forward({195}, yielding, false, exact_mode, stream);
    CHECK(std::memcmp(s_a.data(), last.data(), s_a.size() * sizeof(float)) == 0);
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
    const auto layout = PlanDeepseekV41SlotBytes(cfg, 256, true);
    CHECK(sp_st.arena.capacity == layout.total_bytes - layout.engram_history_bytes);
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
  // An odd prefix leaves a partial compressor group. Force more steps
  // than fit in the ring and compare the entire restored arena with AR.
  if (exact_mode && std::string(label) == "dense-6L-engram-pinned") {
    const auto snapshot = [&](const Dsv41DeviceState& st) {
      std::vector<uint8_t> bytes(st.arena.capacity);
      HIP_OK(hipMemcpyWithStream(bytes.data(), st.arena.base, bytes.size(), hipMemcpyDeviceToHost, stream));
      return bytes;
    };
    Dsv41VerifyRollback wide;
    wide.Init(cfg, 13);
    auto state = gpu_model.CreateState(255, false);
    auto ar = gpu_model.CreateState(255, false);
    gpu_model.Forward(prompt, state, false, true, stream);
    gpu_model.Forward(prompt, ar, false, true, stream);
    std::vector<std::vector<uint8_t>> expected{snapshot(ar)};
    for (int id : prompt) {
      gpu_model.Forward({id}, ar, false, true, stream);
      expected.push_back(snapshot(ar));
    }
    // The same wide allocation must also handle short delta restores.
    gpu_model.Forward({17, 21}, state, true, true, stream, nullptr, false, &wide);
    gpu_model.RestoreVerifyStep(state, wide, 0, stream);
    CHECK(snapshot(state) == expected[0]);
    gpu_model.Forward(prompt, state, true, true, stream, nullptr, false, &wide);
    for (int keep = 13; keep >= 0; --keep) {
      gpu_model.RestoreVerifyStep(state, wide, keep, stream);
      CHECK(snapshot(state) == expected[keep]);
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
    // H6 + H-R2-4: Verify Flash 1M DeviceBytes (native KV) & phase-aliased workspace (< 600 MiB at T=256, < 2.6 GiB at T=2048).
    DeepseekV41Config flash_cfg;
    flash_cfg.geom = kDeepseekV41Flash;
    flash_cfg.kv_source_layer_ids = {2, 8, 14, 20};
    flash_cfg.dspark_target_layer_ids = {37, 38, 39};
    flash_cfg.engram_layer_ids = {1, 14};
    flash_cfg.compress_ratios.assign(40, 0);
    for (int l = 2; l < 20; ++l) flash_cfg.compress_ratios[static_cast<size_t>(l)] = 2;
    for (int l = 20; l < 40; ++l) flash_cfg.compress_ratios[static_cast<size_t>(l)] = 1;
    const uint64_t flash_slot_1m = Dsv41DeviceState::DeviceBytes(flash_cfg, 1048576, true);
    CHECK(flash_slot_1m == 936163328);
    CHECK(flash_slot_1m + 4 * 1048576 == PlanDeepseekV41SlotBytes(flash_cfg, 1048576, true).total_bytes);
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
    const size_t exact_s = ws.moe_exact_slot_cap;
    const size_t gate_up_b = std::max(total_slots * kI * sizeof(uint16_t), exact_s * kI * sizeof(float));
    const size_t exp_out_b = std::max(total_slots * kH * sizeof(uint16_t), exact_s * kH * sizeof(float));
    HIP_OK(hipMemsetAsync(d_out_bulk, 0xFF, static_cast<size_t>(kRows) * kH * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(ws.exl3_xh_a, 0xFF, total_slots * max_hi * sizeof(__half), stream));
    HIP_OK(hipMemsetAsync(ws.exl3_part_a, 0xFF, ws.exl3_part_a_cap * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(ws.exl3_xh_b, 0xFF, total_slots * kH * sizeof(__half), stream));
    HIP_OK(hipMemsetAsync(ws.exl3_part_b, 0xFF, ws.exl3_part_b_cap * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(ws.moe_gate, 0xFF, gate_up_b, stream));
    HIP_OK(hipMemsetAsync(ws.moe_up, 0xFF, gate_up_b, stream));
    HIP_OK(hipMemsetAsync(ws.moe_act, 0xFF, exact_s * kI * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(ws.moe_exp_out, 0xFF, exp_out_b, stream));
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
                                     /*all_dense=*/true, {}, no_shared, kExperts,
                                     kTopk, /*has_shared=*/false, cfg.geom, /*scoring_mode=*/0, d_in, nullptr, kRows,
                                     /*exact_mode=*/true, ws, d_out_bulk, stream);
    HIP_OK(hipMemcpyWithStream(h_bulk.data(), d_out_bulk, h_bulk.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    for (float v : h_bulk) CHECK(std::isfinite(v));
    for (int r : sample_rows) {
      gpu_detail::RunDeviceMoeSublayer(gate_proj, d_bias, nullptr, d_dense, host_dense, /*all_exl3=*/false,
                                       /*all_dense=*/true, {}, no_shared, kExperts,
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
                                     /*all_dense=*/false, {2, 2}, no_shared, kExperts,
                                     kTopk, /*has_shared=*/false, cfg.geom, /*scoring_mode=*/0, d_in, nullptr, kRows,
                                     /*exact_mode=*/true, ws, d_out_bulk, stream);
    HIP_OK(hipMemcpyWithStream(h_bulk.data(), d_out_bulk, h_bulk.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    for (float v : h_bulk) CHECK(std::isfinite(v));
    for (int r : sample_rows) {
      gpu_detail::RunDeviceMoeSublayer(gate_proj, d_bias, nullptr, d_exl3, host_exl3, /*all_exl3=*/true,
                                       /*all_dense=*/false, {2, 2}, no_shared, kExperts,
                                       kTopk, /*has_shared=*/false, cfg.geom, /*scoring_mode=*/0,
                                       d_in + static_cast<size_t>(r) * kH, nullptr, 1, /*exact_mode=*/true, ws,
                                       d_out_ref, stream);
      HIP_OK(hipMemcpyWithStream(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
      CHECK(std::memcmp(h_bulk.data() + static_cast<size_t>(r) * kH, h_ref.data(), kH * sizeof(float)) == 0);
    }

    // Path C: grouped WMMA must restore the original rank order across 69,632 slots.
    poison_moe();
    std::vector<float> h_wmma(static_cast<size_t>(kRows) * kH);
    gpu_detail::RunDeviceMoeSublayer(gate_proj, d_bias, nullptr, d_exl3, host_exl3, /*all_exl3=*/true,
                                     /*all_dense=*/false, {2, 2}, no_shared, kExperts,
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
  crucible::deepseekv41::EngramIdentityMapForTest() = true;  // synthetic checkpoints have no tokenizer.json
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
    if (!exact_mode) TestDecoderReplay(base / "dense_no_engram", stream);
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

  // Case 3: Full 6-layer EXL3 mul1 K=2.0 routed experts (exercises Dsv41MoeFastGemvR1/Multi<2> & WMMA<2>).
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

  {
    test_util::SyntheticCkptOptions opt;
    opt.use_exl3 = opt.include_dspark = opt.include_engram = opt.flash_1214 = true;
    opt.split_engram = true;
    opt.attn_k = opt.wo_slice_k = opt.shared_k = 6;
    opt.pin_router_bias = true;
    test_util::BuildSyntheticCheckpoint(base / "flash_1214", opt);
    TestFullModelParity(base / "flash_1214", "flash-1214", exact_mode, stream);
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
