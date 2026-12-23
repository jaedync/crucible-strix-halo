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

void ExtremeBlocks() {
  constexpr int rows = 17, out = 32;
  auto check = [&](const std::vector<float>& input, const std::vector<uint8_t>& weights,
                   uint8_t scale, float expected) {
    const int in = static_cast<int>(input.size());
    std::vector<float> x(rows * in), ref(rows * out);
    std::vector<uint8_t> w(in * out);
    std::copy(weights.begin(), weights.end(), w.begin());
    for (int r = 0; r < rows; ++r) {
      std::copy(input.begin(), input.end(), x.begin() + r * in);
      ref[r * out] = expected;
    }
    Dsv41DeviceArena arena(1u << 20);
    Dsv41DeviceLinear lin;
    lin.in_dim = in;
    lin.out_dim = out;
    lin.exl3_k = -2;
    lin.weight_fp8 = arena.UploadVector(w);
    lin.block_scale = arena.UploadVector(std::vector<uint8_t>(in / 32, scale));
    const auto* data = arena.UploadVector(x);
    auto* result = arena.UploadVector(ref);
    for (bool exact : {true, false}) {
      HIP_OK(hipMemset(result, 0xff, ref.size() * sizeof(float)));
      gpu_detail::RunDeviceLinear(lin, data, rows, false, exact, nullptr, nullptr, result, nullptr);
      Compare(Read(result, ref.size()), ref, true, exact ? "FP8 extreme exact" : "FP8 extreme prefill");
    }
  };
  std::vector<float> x(32);
  std::vector<uint8_t> w(32);
  x[0] = 1.f;
  x[1] = 0x1p-120f;
  w[1] = 0x38;
  check(x, w, 247, 1.f);
  x[0] = 0x1p120f;
  x[1] = 0.f;
  w[0] = 0x7e;
  w[1] = 0;
  check(x, w, 0, 3.5f);
  w.assign(5120, 0x7e);
  for (float tiny : {0x1p-31f, 0x1.8p-30f}) {
    x.assign(5120, tiny);
    for (int i = 0; i < 5120; i += 32) { x[i] = 1.f; w[i] = 0; }
    check(x, w, 127, 160 * 31 * 448 * tiny);
  }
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

// Each row selects one expert. A homogeneous table with that expert in every
// slot is an independent oracle for offsets, scatter, and per-projection width.
void MixedRoutes(const DeepseekV41Config& cfg, const std::vector<Dsv41DeviceExpert>& experts,
                 const Dsv41DeviceExpert* device, bool exact, int rows) {
  auto g = cfg.geom;
  const int dim = g.hidden_size, n = static_cast<int>(experts.size());
  const auto widths = Dsv41MoeWidths::Detect(experts);
  Require(widths.Mixed() && widths.Grouped() && widths.Fast(), "mixed width plan");
  Dsv41DeviceWorkspace ws;
  ws.Init(cfg, rows, 128);
  Dsv41DeviceArena arena(16u << 20);
  std::vector<float> gate(n * dim), input(rows * dim);
  // With the fixture's temperature 0.5, a large diagonal saturates several
  // sigmoid scores to 1. Keep the selected logit at 4 and the others below 2.
  for (int e = 0; e < n; ++e) gate[e * dim + e] = 1;
  std::mt19937 rng(890 + rows);
  for (auto& v : input) v = float(int(rng() % 31) - 15) / 16;
  for (int r = 0; r < rows; ++r) input[r * dim + r % n] = 2;
  auto* x = arena.UploadVector(input);
  auto* y = arena.UploadVector(std::vector<float>(input.size()));
  Dsv41DeviceLinear router;
  router.in_dim = dim;
  router.out_dim = n;
  router.weight_f32 = arena.UploadVector(gate);
  auto* bias = arena.UploadVector(std::vector<float>(n));
  auto run = [&](const auto& table, const auto* ptr, Dsv41MoeWidths plan, bool ordered) {
    HIP_OK(hipMemset(y, 0xff, input.size() * sizeof(float)));
    HIP_OK(hipMemset(ws.moe_exp_out, 0xff, std::min<size_t>(ws.moe_exact_slot_cap, rows) * dim * sizeof(float)));
    gpu_detail::RunDeviceMoeSublayer(router, bias, nullptr, ptr, table, true, false, plan, {}, n, 1,
                                     false, g, 1, x, nullptr, rows, ordered, ws, y, nullptr);
    return Read(y, input.size());
  };
  auto got = run(experts, device, widths, exact);
  if (!exact || size_t(rows) <= ws.moe_exact_slot_cap) {
    const auto ids = Read(ws.moe_topk_ids, rows);
    for (int r = 0; r < rows; ++r) Require(ids[r] == r % n, "unexpected expert selection");
  }
  std::vector<float> ref(input.size(), NAN);
  for (int e = 0; e < n && e < rows; ++e) {
    const std::vector<Dsv41DeviceExpert> same(n, experts[e]);
    const auto uniform = Dsv41MoeWidths::Detect(same);
    Require(!uniform.Mixed() && uniform.Grouped(), "uniform width plan");
    auto values = run(same, arena.UploadVector(same), uniform, exact);
    for (int r = e; r < rows; r += n) std::copy_n(values.data() + r * dim, dim, ref.data() + r * dim);
  }
  Require(std::any_of(got.begin(), got.end(), [](float v) { return v != 0.f; }), "zero MoE output");
  std::printf("experts=%d rows=%d ", n, rows);
  Compare(got, ref, true, "mixed vs uniform");
  // With one 128-wide chunk, the stagger phase is zero. The exact path checks
  // the third trellis word for K=3.5 independently of both fast kernels.
  if (!exact && rows <= 8) Compare(got, run(experts, device, {}, true), true, "stagger vs ascending");
}

void VerifyRoutes(const DeepseekV41Config& cfg, const Dsv41DeviceLayerWeights& layer) {
  const auto& g = cfg.geom;
  Dsv41DeviceWorkspace ws;
  ws.Init(cfg, 8, 128);
  Dsv41DeviceArena arena(1u << 20);
  constexpr int slots = 16;
  std::vector<int> ids(slots);
  for (int s = 0; s < slots; ++s) ids[s] = s % 8;
  ids.back() = -1;
  std::vector<float> weights(slots, 0.5f), x(8 * g.hidden_size);
  for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 37) - 18) / 16;
  HIP_OK(hipMemcpy(ws.moe_topk_ids, ids.data(), slots * sizeof(int), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(ws.moe_topk_w, weights.data(), slots * sizeof(float), hipMemcpyHostToDevice));
  const float* input = arena.UploadVector(x);
  auto project = [&](const auto* device, Dsv41MoeWidths plan) {
    gpu_detail::RunVerifyMoe(plan, device, slots, 2, g.hidden_size, g.moe_intermediate_size,
                             g.swiglu_limit, input, ws, nullptr, /*split=*/false);
    return Read(ws.moe_exp_out, slots * g.hidden_size);
  };
  auto got = project(layer.d_experts, layer.moe_widths);
  std::vector<float> ref(got.size(), 0.f);
  for (int e = 0; e < 8; ++e) {
    const std::vector<Dsv41DeviceExpert> same(8, layer.experts[e]);
    auto values = project(arena.UploadVector(same), Dsv41MoeWidths::Detect(same));
    for (int s = 0; s < slots; ++s) if (ids[s] == e)
      std::copy_n(values.data() + s * g.hidden_size, g.hidden_size, ref.data() + s * g.hidden_size);
  }
  Compare(got, ref, true, "verify with repeated and missing ranks");
}

// Exercise the production 4-way gate/up and 2-way down split with six live
// experts. Rotate the IDs so both the lowest and highest widths do useful work.
void SplitDecode() {
  constexpr int H = 5120, I = 2304, topk = 6;
  constexpr int k[] = {1, 15, 2, 25, 3, 35, 4};
  Dsv41DeviceArena a(128u << 20);
  std::mt19937 rng(895120);
  auto linear = [&](int in, int out, int width) {
    Dsv41DeviceLinear lin;
    lin.in_dim = in;
    lin.out_dim = out;
    lin.exl3_k = width;
    std::vector<uint32_t> tiles((in / 16) * (out / 16) * crucible::TileDwords(width));
    for (auto& v : tiles) v = rng();
    lin.tiles = a.UploadVector(tiles);
    lin.in_scale = a.UploadVector(std::vector<__half>(in, __float2half(0.125f)));
    lin.out_scale = a.UploadVector(std::vector<__half>(out, __float2half(0.125f)));
    return lin;
  };
  std::vector<Dsv41DeviceExpert> experts;
  for (int i = 0; i < 7; ++i)
    experts.push_back({linear(H, I, k[i]), linear(I, H, k[(i + 3) % 7]), linear(H, I, k[i])});
  std::vector<float> x(H);
  for (float& v : x) v = float(int(rng() % 31) - 15) / 16;
  auto* input = a.UploadVector(x);
  Dsv41DeviceWorkspace ws;
  ws.moe_topk_w = a.UploadVector(std::vector<float>(topk, 1.f / topk));
  ws.exl3_xh_a = reinterpret_cast<__half*>(a.AllocBytes(topk * H * sizeof(__half)));
  ws.exl3_xh_b = reinterpret_cast<__half*>(a.AllocBytes(topk * H * sizeof(__half)));
  ws.exl3_part_a = reinterpret_cast<float*>(a.AllocBytes(topk * 2 * H * sizeof(float)));
  ws.exl3_part_b = reinterpret_cast<float*>(a.AllocBytes(topk * 4 * I * sizeof(float)));
  ws.moe_gate = reinterpret_cast<float*>(a.AllocBytes(topk * I * sizeof(float)));
  ws.moe_up = reinterpret_cast<float*>(a.AllocBytes(topk * I * sizeof(float)));
  ws.moe_exp_out = reinterpret_cast<float*>(a.AllocBytes(topk * H * sizeof(float)));
  auto project = [&](const auto& table) {
    HIP_OK(hipMemset(ws.exl3_part_a, 0xff, topk * 2 * H * sizeof(float)));
    HIP_OK(hipMemset(ws.exl3_part_b, 0xff, topk * 4 * I * sizeof(float)));
    gpu_detail::RunVerifyMoe(Dsv41MoeWidths::Detect(table), a.UploadVector(table), topk, topk, H, I,
                             10.f, input, ws, nullptr, /*split=*/true);
    return Read(ws.moe_exp_out, topk * H);
  };
  for (int phase : {0, 3}) {
    std::vector<int> ids(topk);
    for (int s = 0; s < topk; ++s) ids[s] = (s + phase) % 7;
    ws.moe_topk_ids = a.UploadVector(ids);
    const auto got = project(experts);
    std::vector<float> ref(got.size());
    for (int s = 0; s < topk; ++s) {
      auto values = project(std::vector<Dsv41DeviceExpert>(7, experts[ids[s]]));
      std::copy_n(values.data() + s * H, H, ref.data() + s * H);
    }
    Compare(got, ref, true, "5120x2304 split decode");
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
  if (!split) {
    for (int n : {1, 4, 8, 96, 257, 4096}) MixedRoutes(gpu.cfg, layer.experts, layer.d_experts, exact, n);
    for (const auto& ml : gpu.dspark.layers) MixedRoutes(gpu.cfg, ml.experts, ml.d_experts, exact, 5);
    VerifyRoutes(gpu.cfg, layer);
  }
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
    ExtremeBlocks();
    if (!exact) SplitDecode();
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
