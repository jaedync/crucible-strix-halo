// Build with tests/deepseekv41/build_rexl3_gpu.sh. Run both with and without CRUCIBLE_EXACT=1.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "../../engine/model/deepseekv41/gpu_model.h"
#include "synthetic_ckpt.h"

#include <bit>
#include <filesystem>
#include <random>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace crucible::deepseekv41;

namespace crucible::deepseekv41 {
void RunDsv41DeviceLinearTu(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round, bool exact,
                            __half* xh, float* part, float* dst, hipStream_t stream, size_t cap) {
  gpu_detail::RunDeviceLinear(lin, src, rows, round, exact, xh, part, dst, stream, cap);
}
}  // namespace crucible::deepseekv41

namespace {
void Require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

template <class T>
std::vector<T> Read(const T* device, size_t n) {
  std::vector<T> v(n);
  HIP_OK(hipMemcpy(v.data(), device, n * sizeof(T), hipMemcpyDeviceToHost));
  return v;
}

void Compare(const std::vector<float>& got, const std::vector<float>& ref, bool exact, const char* tag) {
  float max_error = 0;
  size_t mismatches = 0;
  Require(got.size() == ref.size(), "length mismatch");
  for (size_t i = 0; i < got.size(); ++i) {
    Require(std::isfinite(got[i]) && std::isfinite(ref[i]), "non-finite projection");
    max_error = std::max(max_error, std::fabs(got[i] - ref[i]));
    mismatches += std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(ref[i]);
  }
  std::printf("%s n=%zu max_abs=%.8g bit_diffs=%zu\n", tag, got.size(), max_error, mismatches);
  Require(exact ? mismatches == 0 : max_error < 1e-4f, tag);
}

void Dense(int rows, int in, int out, bool exact) {
  std::mt19937 rng(89 + in);
  std::vector<uint8_t> w(in * out), scales(w.size() / 1024);
  std::vector<float> full(w.size()), input(rows * in);
  for (auto& s : scales) s = 109 + rng() % 5;
  for (size_t i = 0; i < w.size(); ++i) {
    w[i] = (rng() % 127) | (rng() & 128);
    const size_t block = (i / in / 32) * (in / 32) + (i % in) / 32;
    full[i] = F8E4M3FnToF32(w[i]) * F8E8M0ToF32(scales[block]);
  }
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  for (auto& x : input) x = dist(rng);
  Dsv41DeviceArena arena(8192 + full.size() * 6 + input.size() * 4 + rows * out * 8);
  Dsv41DeviceLinear fp8, ref;
  fp8.in_dim = ref.in_dim = in;
  fp8.out_dim = ref.out_dim = out;
  fp8.exl3_k = -2;
  fp8.weight_fp8 = arena.UploadVector(w);
  fp8.block_scale = arena.UploadVector(scales);
  ref.weight_f32 = arena.UploadVector(full);
  auto* x = arena.UploadVector(input);
  auto* y = arena.UploadVector(std::vector<float>(rows * out, NAN));
  auto* z = arena.UploadVector(std::vector<float>(rows * out, NAN));
  gpu_detail::RunDeviceLinear(ref, x, rows, false, true, nullptr, nullptr, z, nullptr);
  gpu_detail::RunDeviceLinear(fp8, x, rows, false, exact, nullptr, nullptr, y, nullptr);
  Compare(Read(y, rows * out), Read(z, rows * out), exact || rows <= 8, "FP8 vs expanded F32");
  if (rows == 4) {
    // All-dense routed tables use a separate scalar-lane reduction.
    auto* ids = arena.UploadVector(std::vector<int>(rows));
    auto apply = [&](const auto& lin, float* dst) {
      auto* experts = arena.UploadVector(std::vector<Dsv41DeviceExpert>{{lin, lin, lin}});
      HIP_OK(hipMemset(dst, 0xff, rows * out * sizeof(float)));
      hipLaunchKernelGGL(Dsv41MoeDenseLinearKernel, dim3(out / 8, rows), dim3(256), 0, nullptr,
                         experts, ids, x, rows, 1, in, out, 0, 0, dst);
    };
    apply(fp8, y);
    apply(ref, z);
    Compare(Read(y, rows * out), Read(z, rows * out), true, "FP8 dense expert");
  }
}

void Checkpoint(bool split, bool exact) {
  auto dir = fs::temp_directory_path() / ("dsv41-rexl3-" + std::to_string(getpid()));
  test_util::SyntheticCkptOptions opt;
  opt.use_exl3 = opt.split_engram = opt.rexl3 = true;
  opt.split_fp8_wo_a = split;
  test_util::BuildSyntheticCheckpoint(dir, opt);
  auto host = LoadDeepseekV41HostCheckpoint(dir.string());
  st::Checkpoint index(dir.string());
  Dsv41TensorReader reader(index);
  Require(vision_gpu_detail::VisionLinearArenaBytes(reader, "layers.0.attn.wq_a", 128, 128) ==
              PlanDsv41Fp8Bytes(128, 128), "FP8 vision linear sizing");
  auto gpu = LoadDeepseekV41GpuWeights(dir.string(), true, {2, 4096, 4096});
  Require(gpu.stream_stats.max_open_shard_fds == 1, "stream FD cap");
  Require(gpu.dspark.loaded && gpu.dspark.layers.size() == 3 && gpu.dspark.main_proj.IsBlockFp8(), "MTP upload");
  for (const auto& ml : gpu.dspark.layers)
    Require(ml.wq_a.IsBlockFp8() && ml.wq_b.IsBlockFp8() && ml.wo_b.IsBlockFp8() && ml.wkv.IsBlockFp8() &&
            ml.wo_a_groups.back().IsBlockFp8() && ml.shared_expert.w2.IsBlockFp8(), "MTP FP8 formats");
  const auto& layer = gpu.layers.at(2);
  Require(layer.indexer.wq_b.IsBlockFp8(), "indexer upload");
  const auto& g = gpu.cfg.geom;
  for (int rows : {1, 4, 97}) {
    Dsv41DeviceArena arena(4u << 20);
    std::vector<float> x(rows * g.num_attention_heads * g.head_dim), ref(rows * g.OTotalRank());
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 17) - 8) / 8.f;
    for (int t = 0; t < rows; ++t) for (int j = 0; j < g.o_groups; ++j) {
      const int r = t * g.o_groups + j;
      host.layers[2].wo_a_groups[j].ApplyRow(x.data() + r * g.OGroupInDim(), ref.data() + r * g.o_lora_rank, false);
    }
    auto* y = arena.UploadVector(std::vector<float>(ref.size(), NAN));
    auto* input = arena.UploadVector(x);
    gpu_detail::RunBlockFp8(layer.wo_a_groups.front(), layer.d_wo_a_groups, g.o_groups, input, rows, false, exact, y, nullptr);
    auto raw = Read(y, ref.size());
    Compare(raw, ref, exact || rows <= 8, split ? "sliced wo_a" : "unsplit wo_a");
    // Check the FP32 error before the BF16 cast: a one-bit WMMA difference at
    // a rounding midpoint can become a full BF16 step. Check the cast bitwise.
    for (auto& value : raw)
      value = crucible::exl3_host::Bf16BitsToF32(crucible::exl3_host::F32ToBf16Bits(value));
    HIP_OK(hipMemset(y, 0xff, ref.size() * sizeof(float)));
    gpu_detail::RunWoAGroupsGpu(layer.wo_a_groups, layer.d_wo_a_groups, layer.wo_a_exl3_k, g, rows, exact,
                               input, nullptr, nullptr, 0, y, nullptr);
    Compare(Read(y, ref.size()), raw, true, "wo_a BF16 rounding");
  }
  fs::remove_all(dir);
}
}  // namespace

int main() {
  try {
    const bool exact = crucible::NumericsExact();
    std::printf("REXL3 exact_mode=%d\n", exact);
    for (int rows : {1, 4, 6, 8, 64, 97, 4096}) Dense(rows, 160, 96, exact);
    Dense(96, 5120, 1280, exact);
    Checkpoint(false, exact);
    Checkpoint(true, exact);
    HIP_OK(hipDeviceSynchronize());
    std::puts("REXL3 PASS");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "REXL3 failed: %s\n", e.what());
    return 1;
  }
}
