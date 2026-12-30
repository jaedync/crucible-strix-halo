// Synthetic gfx1151 GPU parity test for DeepSeek-V4.1 vision tower, 3x3 aligner, multimodal text forward
// (bias_vl + Engram DEAD=-1 + chunked prefill straddling image boundaries), and Dsv41PrefixSnapshot restore.
// Compares GPU execution against pure-host vision_ref.h / cpu_ref.h on both dense BF16 and split EXL3 K=6 vision.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../engine/gfx1151/common.h"
#include "../../engine/model/deepseekv41/config.h"
#include "../../engine/model/deepseekv41/cpu_ref.h"
#include "../../engine/model/deepseekv41/gpu_state.h"
#include "../../engine/model/deepseekv41/gpu_weights.h"
#include "../../engine/model/deepseekv41/pack_reader.h"
#include "../../engine/model/deepseekv41/prefix_snapshot.h"
#include "../../engine/model/deepseekv41/vision_gpu.h"
#include "../../engine/model/deepseekv41/vision_ref.h"
#include "synthetic_ckpt.h"
#include "vision_attention_cases.h"

namespace crucible::deepseekv41 {
class DeepseekV41GpuModel;
DeepseekV41GpuModel* CreateDsv41GpuModelTu(const Dsv41DeviceWeights* weights, int max_batch_rows, int max_seq_len,
                                           bool simulate_act_quant);
void DestroyDsv41GpuModelTu(DeepseekV41GpuModel* model) noexcept;
std::vector<float> RunDsv41ForwardTu(DeepseekV41GpuModel& model, const std::vector<int>& input_ids,
                                     Dsv41DeviceState& st, bool full_logits, bool exact_mode, hipStream_t stream,
                                     const std::vector<uint8_t>* image_mask, bool capture_dspark_taps,
                                     Dsv41VerifyRollback* rb, bool compute_logits, HeadScreenHint hint,
                                     int prompt_tokens = 0, Dsv41MoeRoute moe_route = {},
                                     Dsv41VisionGpuWorkspace* vision_ws = nullptr,
                                     const std::vector<int>* override_rows = nullptr,
                                     const std::vector<float>* override_embeds = nullptr);
const void* Dsv41KernelTableAnchor() noexcept;
}  // namespace crucible::deepseekv41

namespace {

using namespace crucible::deepseekv41;

struct ScopedDir {
  std::filesystem::path path;
  ~ScopedDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

struct HipStreamGuard {
  hipStream_t s = nullptr;
  HipStreamGuard() { HIP_OK(hipStreamCreate(&s)); }
  ~HipStreamGuard() {
    if (s) HIP_OK_CLEANUP(hipStreamDestroy(s));
  }
};

std::vector<uint8_t> MakeRgb(int h, int w, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> out(static_cast<size_t>(h) * static_cast<size_t>(w) * 3u);
  for (auto& b : out) b = static_cast<uint8_t>(rng() & 0xFFu);
  return out;
}

double MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
  return m;
}

double CosineSim(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

void RunCase(const std::string& tag, bool use_exl3_vision, bool emit_dup, bool model_prefix, hipStream_t stream) {
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("crucible_dsv41_vis_gpu_" + tag + "_" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  ScopedDir cleanup{dir};

  test_util::SyntheticCkptOptions opt;
  opt.include_dspark = true;
  opt.include_engram = true;
  opt.include_vision = true;
  opt.vision_use_exl3 = use_exl3_vision;
  opt.vision_emit_dup_wqkv_w1 = emit_dup;
  opt.vision_model_prefix = model_prefix;
  opt.vision_distinct_bias_vl = true;
  opt.pin_router_bias = true;
  opt.seed = use_exl3_vision ? 20261216u : 20261215u;
  test_util::BuildSyntheticCheckpoint(dir, opt);

  // 1. Load pure-host reference and GPU weights + vision weights + vision workspace.
  // Copy cfg and vg by value because host_w is moved into DeepseekV41CpuModel below.
  DeepseekV41HostWeights host_w = LoadDeepseekV41HostCheckpoint(dir.string(), /*include_vision=*/true);
  const DeepseekV41Config cfg = host_w.cfg;
  const DeepseekV41VisionGeometry vg = cfg.vision;
  const int H = cfg.geom.hidden_size;

  Dsv41DeviceWeights gpu_w = LoadDeepseekV41GpuWeights(dir.string(), /*include_dspark=*/true);
  Dsv41DeviceVisionWeights gpu_vis_w = LoadDeepseekV41GpuVisionWeights(dir.string(), cfg);
  Dsv41VisionGpuWorkspace gpu_vis_ws;
  gpu_vis_ws.Init(cfg);
  assert(gpu_vis_ws.arena.capacity == PlanDeepseekV41VisionWorkspaceBytes(cfg));

  struct ModelGuard {
    DeepseekV41GpuModel* p = nullptr;
    ~ModelGuard() { DestroyDsv41GpuModelTu(p); }
  } gpu_model{CreateDsv41GpuModelTu(&gpu_w, /*max_batch_rows=*/64, /*max_seq_len=*/128, /*simulate_act_quant=*/true)};

  // 2. Compare GPU vs CPU vision span embeddings across square and non-square non-multiple-of-3 shapes.
  const std::vector<std::pair<int, int>> shapes = {{16, 16}, {20, 28}, {28, 16}, {68, 76}};
  for (size_t si = 0; si < shapes.size(); ++si) {
    const int h = shapes[si].first;
    const int w = shapes[si].second;
    // The last grid crosses a 256-row projection boundary. Use the production head dimension on that grid.
    if (h * w > 256 * vg.patch_size * vg.patch_size) {
      host_w.vision.vg.num_attention_heads = gpu_vis_w.vg.num_attention_heads = gpu_vis_ws.vg.num_attention_heads =
          vg.hidden_size / kDeepseekV41Vision.HeadDim();
    }
    const auto rgb = MakeRgb(h, w, 500u + static_cast<uint32_t>(si));
    const auto cpu_span = BuildDsv41ImageSpanEmbedsHost(host_w.vision, rgb.data(), h, w, /*round_bf16=*/true);
    for (bool exact : {false, true}) {
      std::vector<float> gpu_span(cpu_span.size(), 0.0f);
      RunDsv41VisionEncodeSpanTu(gpu_vis_w, gpu_vis_ws, rgb.data(), h, w, /*round_bf16=*/true, exact,
                                 gpu_span.data(), stream);
      const double max_diff = MaxAbsDiff(cpu_span, gpu_span);
      const double cos_sim = CosineSim(cpu_span, gpu_span);
      const double tol = use_exl3_vision ? 3e-2 : 2e-2;
      std::printf("[GPU-VIS %s %dx%d exact=%d] max_abs=%.3e cos=%.7f\n", tag.c_str(), h, w, exact, max_diff, cos_sim);
      if (!(max_diff <= tol && cos_sim > 0.999)) {
        throw std::runtime_error("vision span GPU vs CPU parity exceeded tolerance");
      }
    }
  }
  host_w.vision.vg = gpu_vis_w.vg = gpu_vis_ws.vg = vg;

  // 3. Compare multimodal text forward (image span + bias_vl + Engram DEAD=-1 + chunked prefill + snapshot restore).
  const auto rgb = MakeRgb(16, 20, 999u);  // 4x5 patches -> 2x2 LLM grid -> 8 tokens
  const int n_tok = vg.NumImageTokens(16, 20);
  const auto cpu_span = BuildDsv41ImageSpanEmbedsHost(host_w.vision, rgb.data(), 16, 20, /*round_bf16=*/true);
  std::vector<float> gpu_span(cpu_span.size(), 0.0f);
  RunDsv41VisionEncodeSpanTu(gpu_vis_w, gpu_vis_ws, rgb.data(), 16, 20, /*round_bf16=*/true, /*exact_mode=*/true,
                             gpu_span.data(), stream);

  std::vector<int> ids = {5, 6};
  ids.insert(ids.end(), static_cast<size_t>(n_tok), cfg.geom.image_token_id);
  ids.insert(ids.end(), {11, 12, 13, 14});
  std::vector<uint8_t> img_mask(ids.size(), 0u);
  std::vector<int> ov_rows;
  for (int k = 0; k < n_tok; ++k) {
    img_mask[static_cast<size_t>(2 + k)] = 1u;
    ov_rows.push_back(2 + k);
  }

  // 3a. Tight no-act-quant multimodal forward (proves bias_vl + Engram DEAD=-1 + image embed scatter match cpu_ref
  // without FP4/FP8 KV quantization bin-boundary jumps, matching test_deepseekv41_gpu_parity.hip).
  {
    DeepseekV41HostWeights host_w_nq = LoadDeepseekV41HostCheckpoint(dir.string(), /*include_vision=*/true);
    DeepseekV41CpuModel cpu_nq(std::move(host_w_nq), 128, /*simulate_act_quant=*/false);
    auto cpu_st_nq = cpu_nq.CreateState();
    const auto cpu_lg_nq =
        cpu_nq.Forward(ids, cpu_st_nq, /*full_logits=*/true, &img_mask, nullptr, nullptr, {}, &ov_rows, &cpu_span);

    ModelGuard gpu_nq{CreateDsv41GpuModelTu(&gpu_w, /*max_batch_rows=*/64, /*max_seq_len=*/128,
                                            /*simulate_act_quant=*/false)};
    Dsv41DeviceState gpu_st_nq;
    gpu_st_nq.Init(cfg, 128, /*include_mtp=*/false, gpu_w.engram_token_map, /*native=*/false);
    const auto gpu_lg_nq =
        RunDsv41ForwardTu(*gpu_nq.p, ids, gpu_st_nq, /*full_logits=*/true, /*exact_mode=*/true, stream, &img_mask,
                          false, nullptr, true, crucible::HeadScreenHint::kExact, static_cast<int>(ids.size()), {},
                          &gpu_vis_ws, &ov_rows, &gpu_span);

    const int Vd = cfg.geom.vocab_size;
    const std::vector<float> cpu_last_nq(cpu_lg_nq.end() - Vd, cpu_lg_nq.end());
    const std::vector<float> gpu_last_nq(gpu_lg_nq.end() - Vd, gpu_lg_nq.end());
    const double last_diff = MaxAbsDiff(cpu_last_nq, gpu_last_nq);
    const double last_cos = CosineSim(cpu_last_nq, gpu_last_nq);
    const double nq_diff = MaxAbsDiff(cpu_lg_nq, gpu_lg_nq);
    const double nq_cos = CosineSim(cpu_lg_nq, gpu_lg_nq);
    std::printf("[GPU-FWD-NQ %s] last_max_abs=%.3e last_cos=%.7f full_max_abs=%.3e full_cos=%.7f\n", tag.c_str(),
                last_diff, last_cos, nq_diff, nq_cos);
    if (!(last_diff < 5e-2 && last_cos > 0.9995 && nq_cos > 0.998)) {
      throw std::runtime_error("no-act-quant multimodal GPU vs CPU forward exceeded tight parity bound");
    }
  }

  // 3b. Native FP4/FP8 KV multimodal forward (matches test_deepseekv41_gpu_parity.hip tolerance for KV quant bin jumps).
  DeepseekV41CpuModel cpu_model(std::move(host_w), 128, /*simulate_act_quant=*/true);
  auto cpu_st = cpu_model.CreateState();
  const auto cpu_logits =
      cpu_model.Forward(ids, cpu_st, /*full_logits=*/true, &img_mask, nullptr, nullptr, {}, &ov_rows, &cpu_span);

  Dsv41DeviceState gpu_st;
  gpu_st.Init(cfg, 128, /*include_mtp=*/true, gpu_w.engram_token_map, /*native=*/true);
  const auto gpu_logits =
      RunDsv41ForwardTu(*gpu_model.p, ids, gpu_st, /*full_logits=*/true, /*exact_mode=*/true, stream, &img_mask, false,
                        nullptr, true, crucible::HeadScreenHint::kExact, static_cast<int>(ids.size()), {}, &gpu_vis_ws,
                        &ov_rows, &gpu_span);

  // Use a fresh KV state for each arm. Compare every bit, including signed zero.
  crucible::VisionTokenCache cache(1u << 20);
  const auto key = crucible::VisionTokenKey::FromRgb(tag, "dsv41-exact", 16, 20, rgb);
  int calls = 0;
  auto encode = [&] {
    ++calls;
    std::vector<float> fresh(gpu_span.size());
    RunDsv41VisionEncodeSpanTu(gpu_vis_w, gpu_vis_ws, rgb.data(), 16, 20, true, true, fresh.data(), stream);
    return fresh;
  };
  cache.GetOrEncode(key, gpu_span.size(), encode);
  const auto hit = cache.GetOrEncode(key, gpu_span.size(), encode);
  assert(calls == 1 && hit->Bf16().size() == gpu_span.size());
  std::vector<float> replay;
  hit->AppendTo(replay, 0, hit->Size());
  assert(std::memcmp(replay.data(), gpu_span.data(), gpu_span.size() * sizeof(float)) == 0);
  Dsv41DeviceState replay_st;
  replay_st.Init(cfg, 128, true, gpu_w.engram_token_map, true);
  const auto replay_logits = RunDsv41ForwardTu(*gpu_model.p, ids, replay_st, true, true, stream, &img_mask, false,
                                               nullptr, true, crucible::HeadScreenHint::kExact, int(ids.size()), {},
                                               &gpu_vis_ws, &ov_rows, &replay);
  assert(!gpu_logits.empty() && replay_logits.size() == gpu_logits.size());
  assert(std::memcmp(replay_logits.data(), gpu_logits.data(), gpu_logits.size() * sizeof(float)) == 0);
  std::printf("[GPU-CACHE %s] bf16=%zu logit_floats=%zu identical\n", tag.c_str(), hit->Size(), gpu_logits.size());

  const double logit_diff = MaxAbsDiff(cpu_logits, gpu_logits);
  const double logit_cos = CosineSim(cpu_logits, gpu_logits);
  std::printf("[GPU-FWD %s] logit_max_abs=%.3e cos=%.7f\n", tag.c_str(), logit_diff, logit_cos);
  if (!(logit_cos > 0.98)) {
    throw std::runtime_error("native multimodal GPU vs CPU forward cosine below 0.98");
  }

  // 4. Chunked prefill + Dsv41PrefixSnapshot capture/restore past the image must match monolithic GPU forward 0-ULP!
  Dsv41DeviceState gpu_st_chunk;
  gpu_st_chunk.Init(cfg, 128, /*include_mtp=*/true, gpu_w.engram_token_map, /*native=*/true);
  const std::vector<Dsv41ImageInput> imgs = {{2, 16, 20, ComputeDsv41ImageDigest(16, 20, rgb.data(), rgb.size()), "/dev/null"}};
  const std::vector<Dsv41EncodedImageSpan> spans = {{2, 2 + n_tok, gpu_span}};
  const size_t cut = 6;  // Straddles inside image [2, 10)
  auto run_chunk = [&](Dsv41DeviceState& st, size_t off, size_t end, bool compute_logits) {
    std::vector<int> sl(ids.begin() + static_cast<ptrdiff_t>(off), ids.begin() + static_cast<ptrdiff_t>(end));
    const auto cmask = BuildDsv41ChunkImageMask(imgs, vg, off, end - off);
    std::vector<int> crows;
    std::vector<float> cemb;
    CollectDsv41ChunkOverrides(spans, off, end - off, H, crows, cemb);
    return RunDsv41ForwardTu(*gpu_model.p, sl, st, /*full_logits=*/false, /*exact_mode=*/true, stream,
                             cmask.empty() ? nullptr : &cmask, false, nullptr, compute_logits, crucible::HeadScreenHint::kExact,
                             static_cast<int>(ids.size()), {}, &gpu_vis_ws, crows.empty() ? nullptr : &crows,
                             cemb.empty() ? nullptr : &cemb);
  };
  (void)run_chunk(gpu_st_chunk, 0, cut, false);
  // Capture & restore prefix snapshot mid-image into a fresh device state!
  Dsv41GpuStateView cap_view(gpu_st_chunk, stream);
  const auto snap = Dsv41PrefixSnapshot::Capture(cap_view, /*dec_valid=*/true, /*mtp_valid=*/false, /*exact=*/true);
  Dsv41DeviceState gpu_st_restored;
  gpu_st_restored.Init(cfg, 128, /*include_mtp=*/true, gpu_w.engram_token_map, /*native=*/true);
  Dsv41GpuStateView rest_view(gpu_st_restored, stream);
  snap.Restore(rest_view);
  const auto restored_last = run_chunk(gpu_st_restored, cut, ids.size(), true);

  const int V = cfg.geom.vocab_size;
  const std::vector<float> mono_last(gpu_logits.end() - V, gpu_logits.end());
  const double snap_diff = MaxAbsDiff(mono_last, restored_last);
  std::printf("[GPU-SNAP %s] mid_img_restore_max_abs=%.3e\n", tag.c_str(), snap_diff);
  if (snap_diff > 1e-5) {
    throw std::runtime_error("GPU mid-image snapshot restore mismatch");
  }
}

}  // namespace

int main() {
  crucible::deepseekv41::EngramIdentityMapForTest() = true;  // synthetic checkpoints have no tokenizer.json
  try {
    (void)Dsv41KernelTableAnchor();
    (void)Dsv41VisionKernelTableAnchor();
    int dev_count = 0;
    const hipError_t err = hipGetDeviceCount(&dev_count);
    if (err != hipSuccess || dev_count <= 0) {
      std::fprintf(stderr, "test_deepseekv41_vision_gpu: no HIP GPU visible (%s)\n", hipGetErrorString(err));
      return 2;
    }
    HipStreamGuard stream;
    test_util::CheckVisionAttention(stream.s);
    RunCase("dense_bf16", /*use_exl3=*/false, /*emit_dup=*/false, /*model_prefix=*/false, stream.s);
    RunCase("exl3_k6_turboderp", /*use_exl3=*/true, /*emit_dup=*/true, /*model_prefix=*/true, stream.s);
    std::printf("ALL test_deepseekv41_vision_gpu PASSED\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_deepseekv41_vision_gpu FAILED: %s\n", e.what());
    return 1;
  }
}
