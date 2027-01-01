// SPDX-License-Identifier: Apache-2.0
// GPU vs CPU reference parity test for Meta Muse-Glimmer-1.5-30B (gfx1151).
// Verifies BOTH default fast mode and CRUCIBLE_EXACT=1 mode across:
//   1. Dense BF16 target (prefill, SWA wrap-around > swa_cap, serial decode, prefix cache restore).
//   2. Mixed EXL3 mul1 target with K in {2.5, 3, 3.5, 4, 5, 6, 8} + padded lm_head (vocab=250, out_dim=256).
//   3. EXL3 + dense BF16 DFlash2 drafter context commit + block proposal GPU vs CPU parity.
//   4. Linear DFlash2 speculative verify & rollback exact parity vs serial AR.
//   5. 31-node --dflash-tree single-slot AND batched C=4 tree verify exact parity vs serial AR!
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../../engine/exl3/host_exl3.h"
#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/gfx1151/runtime_memory_policy.h"
#include "../../engine/model/muse_glimmer/cpu_forward.h"
#include "../../engine/model/muse_glimmer/dflash_cpu_forward.h"
#include "../../engine/model/muse_glimmer/family.h"
#include "../../engine/model/muse_glimmer/gpu_forward.h"

#include "vision_serve_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::muse_glimmer;

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

struct TensorBlob {
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

static uint16_t F32ToF16(float x) {
  __half h = __float2half(x);
  uint16_t u = 0;
  std::memcpy(&u, &h, 2);
  return u;
}

static TensorBlob MakeBf16(const std::vector<int64_t>& shape, uint32_t seed, float scale = 0.08f) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  TensorBlob b{"BF16", shape, std::vector<uint8_t>(n * 2)};
  uint32_t s = seed ? seed : 1u;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float v = (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * scale;
    const uint16_t bf = crucible::exl3_host::F32ToBf16Bits(v);
    std::memcpy(b.bytes.data() + i * 2, &bf, 2);
  }
  return b;
}

static TensorBlob MakeConstBf16(const std::vector<int64_t>& shape, float val) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  TensorBlob b{"BF16", shape, std::vector<uint8_t>(n * 2)};
  const uint16_t bf = crucible::exl3_host::F32ToBf16Bits(val);
  for (size_t i = 0; i < n; ++i) std::memcpy(b.bytes.data() + i * 2, &bf, 2);
  return b;
}

static void AddExl3Tensors(std::map<std::string, TensorBlob>& map, const std::string& prefix,
                           int in_dim, int out_dim, int k, uint32_t seed) {
  const int words_u16 = crucible::TileDwords(k) * 2;
  const int64_t a = in_dim / 16, b = out_dim / 16;
  const size_t n_u16 = size_t(a) * size_t(b) * size_t(words_u16);
  TensorBlob trellis{"I16", {a, b, words_u16}, std::vector<uint8_t>(n_u16 * 2)};
  uint32_t s = seed ? seed : 1u;
  for (size_t i = 0; i < n_u16; ++i) {
    s = s * 1664525u + 1013904223u;
    const uint16_t w = uint16_t(s >> 16);
    std::memcpy(trellis.bytes.data() + i * 2, &w, 2);
  }
  TensorBlob suh{"F16", {in_dim}, std::vector<uint8_t>(size_t(in_dim) * 2)};
  TensorBlob svh{"F16", {out_dim}, std::vector<uint8_t>(size_t(out_dim) * 2)};
  for (int i = 0; i < in_dim; ++i) {
    const uint16_t h = F32ToF16(((i & 1) ? 0.12f : -0.11f));
    std::memcpy(suh.bytes.data() + size_t(i) * 2, &h, 2);
  }
  for (int o = 0; o < out_dim; ++o) {
    const uint16_t h = F32ToF16(((o & 1) ? 0.14f : -0.13f));
    std::memcpy(svh.bytes.data() + size_t(o) * 2, &h, 2);
  }
  TensorBlob mul1{"I32", {}, std::vector<uint8_t>(4)};
  const uint32_t marker = kExl3Mul1Marker;
  std::memcpy(mul1.bytes.data(), &marker, 4);
  map[prefix + ".trellis"] = std::move(trellis);
  map[prefix + ".suh"] = std::move(suh);
  map[prefix + ".svh"] = std::move(svh);
  map[prefix + ".mul1"] = std::move(mul1);
}

static void WriteSafetensorsFile(const fs::path& path, const std::map<std::string, TensorBlob>& tensors) {
  std::string hdr = "{";
  size_t off = 0;
  bool first = true;
  for (const auto& [name, blob] : tensors) {
    if (!first) hdr += ",";
    first = false;
    hdr += "\"" + name + "\":{\"dtype\":\"" + blob.dtype + "\",\"shape\":[";
    for (size_t i = 0; i < blob.shape.size(); ++i) {
      if (i) hdr += ",";
      hdr += std::to_string(blob.shape[i]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + blob.bytes.size()) + "]}";
    off += blob.bytes.size();
  }
  hdr += "}";
  while (hdr.size() % 8 != 0) hdr.push_back(' ');
  std::ofstream out(path, std::ios::binary);
  const uint64_t hlen = hdr.size();
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), std::streamsize(hdr.size()));
  for (const auto& [_, blob] : tensors) {
    out.write(reinterpret_cast<const char*>(blob.bytes.data()), std::streamsize(blob.bytes.size()));
  }
  std::ofstream idx(path.parent_path() / "model.safetensors.index.json");
  idx << "{\"metadata\":{\"total_size\":" << off << "},\"weight_map\":{";
  bool ifirst = true;
  for (const auto& [name, _] : tensors) {
    if (!ifirst) idx << ",";
    ifirst = false;
    idx << "\"" << name << "\":\"" << path.filename().string() << "\"";
  }
  idx << "}}\n";
}

static void WriteTinyTarget(const fs::path& dir, bool exl3, bool vision = false) {
  fs::create_directories(dir);
  const auto& g = kMuseGlimmerTiny;
  {
    std::ofstream cfg(dir / "config.json");
    cfg << "{" << (vision ? vision_fixture::kConfigFields : "") << R"(
      "model_type": "muse_glimmer",
      "text_config": {
        "model_type": "muse_glimmer_text",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": 250,
        "max_position_embeddings": 64,
        "sliding_window": 8,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
                        "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.19611613513818404,
        "final_logit_softcapping": 20.0,
        "rope_parameters": {
          "sliding_attention": {"rope_theta": 500000.0},
          "full_attention": {"rope_theta": 0.0}
        },
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0
      }
    })";
  }
  std::map<std::string, TensorBlob> t;
  const std::string kp = "model.language_model.";
  t[kp + "embed_tokens.weight"] = MakeBf16({g.vocab, g.hidden}, 1, 0.25f);
  t[kp + "norm.weight"] = MakeConstBf16({g.hidden}, 1.0f);
  if (exl3) AddExl3Tensors(t, "lm_head", g.hidden, 256, 6, 2);  // padded 256 > vocab 250!
  else t["lm_head.weight"] = MakeBf16({g.vocab, g.hidden}, 2, 0.15f);

  // Mix integer and half-integer EXL3 K values across the 8 layers: {25, 3, 35, 4, 5, 6, 7, 8}!
  const int ks[8][8] = {
      {35, 5, 6, 4, 3, 35, 4, 5},
      {4, 6, 5, 35, 4, 3, 5, 35},
      {25, 4, 5, 3, 6, 25, 4, 7},
      {8, 6, 5, 4, 35, 4, 6, 8},
      {3, 4, 5, 6, 4, 35, 5, 4},
      {35, 6, 4, 5, 3, 4, 6, 35},
      {2, 5, 4, 3, 6, 3, 4, 5},
      {6, 5, 4, 35, 8, 4, 5, 6},
  };
  for (int l = 0; l < g.layers; ++l) {
    const std::string lp = kp + "layers." + std::to_string(l) + ".";
    const uint32_t s = uint32_t(100 + l * 41);
    t[lp + "input_layernorm.weight"] = MakeBf16({g.hidden}, s + 1, 0.05f);
    t[lp + "post_attention_layernorm.weight"] = MakeBf16({g.hidden}, s + 2, 0.05f);
    t[lp + "pre_feedforward_layernorm.weight"] = MakeBf16({g.hidden}, s + 3, 0.05f);
    t[lp + "post_feedforward_layernorm.weight"] = MakeBf16({g.hidden}, s + 4, 0.05f);
    if (exl3) {
      AddExl3Tensors(t, lp + "self_attn.q_proj", g.hidden, g.QDim(), ks[l][0], s + 10);
      AddExl3Tensors(t, lp + "self_attn.k_proj", g.hidden, g.KvDim(), ks[l][1], s + 11);
      AddExl3Tensors(t, lp + "self_attn.v_proj", g.hidden, g.KvDim(), ks[l][2], s + 12);
      AddExl3Tensors(t, lp + "self_attn.gate_proj", g.hidden, g.QDim(), ks[l][3], s + 13);
      AddExl3Tensors(t, lp + "self_attn.o_proj", g.QDim(), g.hidden, ks[l][4], s + 14);
      AddExl3Tensors(t, lp + "mlp.gate_proj", g.hidden, g.intermediate, ks[l][5], s + 15);
      AddExl3Tensors(t, lp + "mlp.up_proj", g.hidden, g.intermediate, ks[l][6], s + 16);
      AddExl3Tensors(t, lp + "mlp.down_proj", g.intermediate, g.hidden, ks[l][7], s + 17);
    } else {
      t[lp + "self_attn.q_proj.weight"] = MakeBf16({g.QDim(), g.hidden}, s + 10);
      t[lp + "self_attn.k_proj.weight"] = MakeBf16({g.KvDim(), g.hidden}, s + 11);
      t[lp + "self_attn.v_proj.weight"] = MakeBf16({g.KvDim(), g.hidden}, s + 12);
      t[lp + "self_attn.gate_proj.weight"] = MakeBf16({g.QDim(), g.hidden}, s + 13);
      t[lp + "self_attn.o_proj.weight"] = MakeBf16({g.hidden, g.QDim()}, s + 14);
      t[lp + "mlp.gate_proj.weight"] = MakeBf16({g.intermediate, g.hidden}, s + 15);
      t[lp + "mlp.up_proj.weight"] = MakeBf16({g.intermediate, g.hidden}, s + 16);
      t[lp + "mlp.down_proj.weight"] = MakeBf16({g.hidden, g.intermediate}, s + 17);
    }
  }
  if (vision) {
    uint32_t seed = 1001;
    vision_fixture::AddWeights([&](const std::string& name, std::vector<int64_t> shape, bool gain) {
      t[name] = gain ? MakeConstBf16(shape, 1.0f) : MakeBf16(shape, ++seed, 0.03f);
    }, [&](const std::string& name, int in, int out) {
      if (exl3) AddExl3Tensors(t, name, in, out, 6, ++seed);
      else t[name + ".weight"] = MakeBf16({out, in}, ++seed, 0.065f);
    });
  }
  WriteSafetensorsFile(dir / "model.safetensors", t);
}

static void WriteTinyDFlash(const fs::path& dir, bool exl3) {
  fs::create_directories(dir);
  const auto& g = kMuseGlimmerTinyDFlash;
  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "architectures": ["DFlash2DraftModel"],
      "model_type": "dflash2",
      "is_causal": false,
      "use_sliding_window": true,
      "layer_types": ["sliding_attention", "sliding_attention"],
      "hidden_act": "silu",
      "attention_bias": false,
      "tie_word_embeddings": false,
      "num_target_layers": 8,
      "hidden_size": 128,
      "intermediate_size": 256,
      "num_hidden_layers": 2,
      "num_attention_heads": 2,
      "num_key_value_heads": 1,
      "head_dim": 128,
      "vocab_size": 250,
      "max_position_embeddings": 64,
      "sliding_window": 16,
      "rms_norm_eps": 1e-5,
      "rope_theta": 500000.0,
      "dflash_config": {
        "block_size": 8,
        "mask_token_id": 249,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 16,
        "selector_top_k": 4,
        "target_layer_ids": [1, 3, 6]
      }
    })";
  }
  std::map<std::string, TensorBlob> t;
  t["candidate_selector.hidden_projection.weight"] = MakeBf16({g.selector_rank, g.hidden}, 501);
  t["candidate_selector.predecessor_codebook"] = MakeBf16({g.vocab, g.selector_rank}, 502);
  t["candidate_selector.successor_codebook"] = MakeBf16({g.vocab, g.selector_rank}, 503);
  t["hidden_norm.weight"] = MakeConstBf16({g.hidden}, 1.0f);
  t["norm.weight"] = MakeConstBf16({g.hidden}, 1.0f);
  if (exl3) AddExl3Tensors(t, "fc", g.FeatureWidth(), g.hidden, 6, 504);
  else t["fc.weight"] = MakeBf16({g.hidden, g.FeatureWidth()}, 504);
  for (int l = 0; l < g.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    const uint32_t s = uint32_t(600 + l * 31);
    t[p + "attention_conv.base_kernel"] = MakeBf16({2, g.conv_taps, g.hidden}, s + 1, 0.2f);
    t[p + "attention_conv.kernel_projection.weight"] = MakeBf16({g.ConvProjOut(), g.hidden}, s + 2, 0.05f);
    t[p + "input_layernorm.weight"] = MakeConstBf16({g.hidden}, 1.0f);
    t[p + "mlp_conv.base_kernel"] = MakeBf16({2, g.conv_taps, g.hidden}, s + 3, 0.2f);
    t[p + "mlp_conv.kernel_projection.weight"] = MakeBf16({g.ConvProjOut(), g.hidden}, s + 4, 0.05f);
    t[p + "post_attention_layernorm.weight"] = MakeConstBf16({g.hidden}, 1.0f);
    t[p + "self_attn.q_norm.weight"] = MakeConstBf16({g.head_dim}, 1.0f);
    t[p + "self_attn.k_norm.weight"] = MakeConstBf16({g.head_dim}, 1.0f);
    if (exl3) {
      AddExl3Tensors(t, p + "self_attn.q_proj", g.hidden, g.QDim(), 6, s + 10);
      AddExl3Tensors(t, p + "self_attn.k_proj", g.hidden, g.KvDim(), 35, s + 11);
      AddExl3Tensors(t, p + "self_attn.v_proj", g.hidden, g.KvDim(), 6, s + 12);
      AddExl3Tensors(t, p + "self_attn.o_proj", g.QDim(), g.hidden, 6, s + 13);
      AddExl3Tensors(t, p + "mlp.gate_proj", g.hidden, g.intermediate, 6, s + 14);
      AddExl3Tensors(t, p + "mlp.up_proj", g.hidden, g.intermediate, 6, s + 15);
      AddExl3Tensors(t, p + "mlp.down_proj", g.intermediate, g.hidden, 6, s + 16);
    } else {
      t[p + "self_attn.q_proj.weight"] = MakeBf16({g.QDim(), g.hidden}, s + 10);
      t[p + "self_attn.k_proj.weight"] = MakeBf16({g.KvDim(), g.hidden}, s + 11);
      t[p + "self_attn.v_proj.weight"] = MakeBf16({g.KvDim(), g.hidden}, s + 12);
      t[p + "self_attn.o_proj.weight"] = MakeBf16({g.hidden, g.QDim()}, s + 13);
      t[p + "mlp.gate_proj.weight"] = MakeBf16({g.intermediate, g.hidden}, s + 14);
      t[p + "mlp.up_proj.weight"] = MakeBf16({g.intermediate, g.hidden}, s + 15);
      t[p + "mlp.down_proj.weight"] = MakeBf16({g.hidden, g.intermediate}, s + 16);
    }
  }
  WriteSafetensorsFile(dir / "model.safetensors", t);
}

static float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

// Compare the production shapes to the same packed WMMA with split scratch disabled.
// The sentinel distinguishes the wide fallback from a launch that wrote partials anyway.
static void TestVerifyFront(hipStream_t stream) {
  constexpr auto g = kMuseGlimmer15_30B;
  constexpr int rows = 64;
  MuseDeviceWorkspace ws(g, rows, 1, ((g.vocab + 127) / 128) * 128);
  CHECK(ws.exl3_partial_cap_floats * sizeof(float) == 10223616);
  uint32_t seed = 57;
  auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
  auto check = [&](int input, std::vector<int> widths, int k, bool expect_split) {
    int output = 0;
    size_t bytes = 0;
    for (int width : widths) {
      output += width;
      bytes += Exl3MatrixBytes(input, width, k) + 4096;
    }
    const int front = SelectMuseFrontSplits(input, output, k);
    const size_t n = size_t(rows) * output;
    DeviceArena pool(bytes + 2 * n * sizeof(float) + size_t(rows) * input * sizeof(float));
    std::vector<float> x(size_t(rows) * input);
    for (auto& v : x) v = float(int(next() >> 16) - 32768) / 65536;
    float* dx = pool.UploadVector(x);
    auto* ref = reinterpret_cast<float*>(pool.AllocBytes(n * sizeof(float)));
    auto* dst = reinterpret_cast<float*>(pool.AllocBytes(n * sizeof(float)));
    MuseExl3Batch wide{}, candidate{};
    int offset = 0;
    for (int width : widths) {
      std::vector<uint8_t> raw(size_t(input / 16) * (width / 16) * crucible::TileDwords(k) * 4);
      for (auto& v : raw) v = uint8_t(next() >> 24);
      std::vector<uint16_t> su(input, F32ToF16(0.1f)), sv(width, F32ToF16(0.125f));
      auto lin = UploadExl3Linear(pool, raw.data(), su.data(), sv.data(), input, width, k, front);
      wide.Add(lin, dx, ref + offset, output);
      candidate.Add(lin, dx, dst + offset, output);
      offset += width;
    }
    const size_t cap = ws.exl3_partial_cap_floats;
    HIP_OK(hipMemsetAsync(ws.exl3_partial, 0xff, cap * sizeof(float), stream));
    // Path 4 also leaves partials untouched, but its input is row-major.
    // Check the first two packed rows to distinguish those two fallbacks.
    uint16_t packed[32], actual[32];
    MusePackWhtBatchKernel<<<dim3(input / 128, rows / 8), 256, 0, stream>>>(wide, rows, ws.exl3_xh, true);
    HIP_OK(hipMemcpyAsync(packed, ws.exl3_xh, sizeof(packed), hipMemcpyDeviceToHost, stream));
    LaunchMuseExl3Batch(wide, rows, ws.exl3_xh, ws.exl3_xh_cap_halves, nullptr, 0, stream);
    HIP_OK(hipStreamSynchronize(stream));
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    HipCaptureGuard guard{stream, true};
    LaunchMuseExl3Batch(candidate, rows, ws.exl3_xh, ws.exl3_xh_cap_halves, ws.exl3_partial, cap,
                        stream, false, ws.exl3_done, ws.exl3_done_cap);
    guard.active = false;
    HIP_OK(hipStreamEndCapture(stream, &graph));
    HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP_OK(hipGraphDestroy(graph));
    for (int replay = 0; replay < 2; ++replay) {
      HIP_OK(hipMemsetAsync(dst, 0xff, n * sizeof(float), stream));
      HIP_OK(hipGraphLaunch(exec, stream));
      HIP_OK(hipStreamSynchronize(stream));
      std::vector<unsigned> counters(candidate.blocks);
      HIP_OK(hipMemcpy(counters.data(), ws.exl3_done, counters.size() * sizeof(unsigned), hipMemcpyDeviceToHost));
      CHECK(std::all_of(counters.begin(), counters.end(), [](unsigned c) { return c == 0; }));
    }
    HIP_OK(hipGraphExecDestroy(exec));
    HIP_OK(hipMemcpy(actual, ws.exl3_xh, sizeof(actual), hipMemcpyDeviceToHost));
    CHECK((std::memcmp(actual, packed, sizeof(packed)) == 0) == !crucible::NumericsExact());
    std::vector<float> a(n), b(n), partial(cap);
    HIP_OK(hipMemcpy(a.data(), ref, n * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(b.data(), dst, n * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(partial.data(), ws.exl3_partial, cap * sizeof(float), hipMemcpyDeviceToHost));
    const size_t used = expect_split && !crucible::NumericsExact() ? 2 * n : 0;
    CHECK(std::all_of(partial.begin(), partial.begin() + used, [](float v) { return std::isfinite(v); }));
    CHECK(std::all_of(partial.begin() + used, partial.end(), [](float v) { return std::isnan(v); }));
    CHECK(std::all_of(a.begin(), a.end(), [](float v) { return std::isfinite(v); }));
    CHECK(std::all_of(b.begin(), b.end(), [](float v) { return std::isfinite(v); }));
    CHECK(used ? MaxAbsDiff(a, b) < 5e-3f : a == b);
  };
  check(g.hidden, {g.QDim(), g.KvDim(), g.KvDim(), g.QDim()}, 4, true);
  check(g.QDim(), {g.hidden}, 5, true);
  check(g.intermediate, {g.hidden}, 4, true);
  check(g.hidden, {g.intermediate, g.intermediate}, 35, false);
  std::puts("FrontTile verify: QKVGate, output, down and gate/up");
}

// Page tables that end at an unmapped address: a read past the last entry stops the test with a GPU fault.
class GuardedPageTables {
 public:
  GuardedPageTables() = default;
  GuardedPageTables(const GuardedPageTables&) = delete;
  GuardedPageTables& operator=(const GuardedPageTables&) = delete;
  ~GuardedPageTables() {
    for (const auto& r : regions_) {
      HIP_OK(hipMemUnmap(r.base, r.size));
      HIP_OK(hipMemRelease(r.memory));
      HIP_OK(hipMemAddressFree(r.base, 2 * r.size));
    }
  }

  uint8_t** Upload(const std::vector<uint8_t*>& pages) {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    size_t unit = 0;
    HIP_OK(hipMemGetAllocationGranularity(&unit, &prop, hipMemAllocationGranularityMinimum));
    const size_t bytes = pages.size() * sizeof(uint8_t*);
    Region r{.size = (bytes + unit - 1) / unit * unit};
    HIP_OK(hipMemAddressReserve(&r.base, 2 * r.size, 0, nullptr, 0));
    HIP_OK(hipMemCreate(&r.memory, r.size, &prop, 0));
    HIP_OK(hipMemMap(r.base, r.size, 0, r.memory, 0));
    hipMemAccessDesc access{};
    access.location = prop.location;
    access.flags = hipMemAccessFlagsProtReadWrite;
    HIP_OK(hipMemSetAccess(r.base, r.size, &access, 1));
    regions_.push_back(r);
    auto* table = static_cast<uint8_t*>(r.base) + r.size - bytes;
    HIP_OK(hipMemcpy(table, pages.data(), bytes, hipMemcpyHostToDevice));
    return reinterpret_cast<uint8_t**>(table);
  }

 private:
  struct Region {
    void* base = nullptr;
    size_t size = 0;
    hipMemGenericAllocationHandle_t memory = nullptr;
  };
  std::vector<Region> regions_;
};

// Reverse the pages to expose any assumption that adjacent token blocks share a base.
template <class Kv>
static MuseKvView<Kv> PagedCopy(DeviceArena& pool, GuardedPageTables& tables, MuseKvView<Kv> flat, int rows, int dim) {
  const size_t plane = size_t(64) * dim * sizeof(Kv);
  std::vector<uint8_t*> pages((rows + 63) / 64);
  for (int i = int(pages.size()) - 1; i >= 0; --i) {
    pages[i] = pool.AllocBytes(2 * plane);
    const size_t off = size_t(i) * 64 * dim;
    const size_t bytes = size_t(std::min(64, rows - i * 64)) * dim * sizeof(Kv);
    HIP_OK(hipMemcpy(pages[i], flat.k + off, bytes, hipMemcpyDeviceToDevice));
    HIP_OK(hipMemcpy(pages[i] + plane, flat.v + off, bytes, hipMemcpyDeviceToDevice));
  }
  return {nullptr, nullptr, tables.Upload(pages), 0};
}

template <class Kv>
static void TestSpecGqa4(hipStream_t stream, int window) {
  constexpr int Q = 32, H = 2, D = 128, max_pos = 197;
  constexpr float scale = 0.342f;
  uint32_t seed = 131;
  auto next = [&] {
    seed = seed * 1664525u + 1013904223u;
    return float(int(seed >> 16) - 32768) / 65536;
  };
  for (const int rows : {16, 17, 31, 32}) {
    const int slots = rows == 16 ? 5 : 4;
    const size_t n = size_t(slots) * rows * Q * D;
    DeviceArena pool(48u << 20);
    GuardedPageTables tables;
    SlotMeta8 meta{};
    SlotKvViews8<Kv> flat{}, paged{}, stages{};
    std::vector<crucible::dflash::TreePaths> paths;
    auto kv = [&](int count) {
      std::vector<Kv> data(size_t(count) * H * D);
      for (auto& v : data) {
        if constexpr (std::is_same_v<Kv, float>) v = next();
        else v = crucible::exl3_host::F32ToBf16Bits(next());
      }
      return pool.UploadVector(data);
    };
    for (int b = 0; b < slots; ++b) {
      // With 16 rows, slots 1 and 2 fill their last page.
      constexpr int prefix[] = {0, 31, 32, 62, max_pos}, page_end[] = {0, 48, 112, 62, max_pos};
      meta.pos[b] = rows == 16 ? page_end[b] : prefix[b];
      meta.swa_cap[b] = window;
      flat.slot[b] = {kv(max_pos + rows), kv(max_pos + rows)};
      paged.slot[b] = PagedCopy(pool, tables, flat.slot[b], (b ? meta.pos[b] : max_pos) + rows, H * D);
      stages.slot[b] = {kv(rows), kv(rows)};
      crucible::dflash::Tree tree;
      for (int i = 1; i < rows - (b & 1); ++i) {
        tree.Add(i < 12 ? i - 1 : int((i * 7 + b) % 11), i);
      }
      paths.push_back(crucible::dflash::Layout(tree));
    }
    const auto* device_meta = pool.UploadVector(std::vector<SlotMeta8>{meta});
    const auto* trees = rows == 16 ? nullptr : pool.UploadVector(paths);
    std::vector<float> a(n), b(n);
    for (auto& v : a) v = next();
    for (auto& v : b) v = next();
    auto* q = pool.UploadVector(a);
    auto* gate = pool.UploadVector(b);
    auto* ref = reinterpret_cast<float*>(pool.AllocBytes(n * sizeof(float)));
    auto* out = reinterpret_cast<float*>(pool.AllocBytes(n * sizeof(float)));
    // Compare every split, including the partial statistics, before reduction.
    if (rows == 32) {
      constexpr int splits = 4, parts = Q * splits, elems = parts * (D + 2);
      auto partials = [&](MuseKvView<Kv> view) {
        MuseAttnSplitKvKernel<Kv><<<dim3(Q, splits), 32, 0, stream>>>(
            q, view, Q, H, D, scale, 0, max_pos + rows, window, true, splits,
            out, out + parts * D, out + parts * (D + 1));
        std::vector<float> result(elems);
        HIP_OK(hipMemcpyAsync(result.data(), out, elems * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipStreamSynchronize(stream));
        return result;
      };
      CHECK(partials(flat.slot[0]) == partials(paged.slot[0]));
    }
    for (bool full : {false, true}) {
      const bool bf16_act = rows == 17 || rows == 32;
      const dim3 grid(Q, slots, (rows + 15) / 16);
      HIP_OK(hipMemsetAsync(out, 0xff, n * sizeof(float), stream));
      MuseAttnSpecSlotsWmmaKernel<Kv><<<grid, 128, 0, stream>>>(
          q, gate, flat, stages, meta, rows, Q, H, scale, window, full, bf16_act, ref, trees);
      HIP_OK(hipMemcpyAsync(a.data(), ref, n * sizeof(float), hipMemcpyDeviceToHost, stream));
      auto check = [&](const SlotKvViews8<Kv>& cache) {
        MuseAttnSpecSlotsGqa4Kernel<Kv><<<dim3(Q / 4, slots, grid.z), 128, 0, stream>>>(
            q, gate, cache, stages, SlotMeta8{}, rows, Q, H, scale, window, full, bf16_act, out, trees, device_meta);
        HIP_OK(hipMemcpyAsync(b.data(), out, n * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipStreamSynchronize(stream));
        CHECK(a == b);
      };
      check(flat);
      if (!full) continue;
      check(paged);
      MuseAttnSpecSlotsWmmaKernel<Kv><<<grid, 128, 0, stream>>>(
          q, gate, paged, stages, meta, rows, Q, H, scale, window, full, bf16_act, out, trees);
      HIP_OK(hipMemcpyAsync(b.data(), out, n * sizeof(float), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(a == b);
    }
  }
  std::printf("Speculative GQA-4: linear, tree, root padding, SWA %d wrap and full KV\n", window);
}

#include "attention_gpu_cases.h"

static int ArgMaxRow(const float* p, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i) if (p[i] > p[best]) best = i;
  return best;
}

// Compare the complete fused MLP with separate up, bias, GELU, packing and down launches.
static void CheckVisionMlp(const MuseLinearRef& up, const MuseLinearRef& down, const float* x, const float* bias,
                           int rows, hipStream_t stream) {
  auto v = kTinyVision;
  v.hidden = up.in_dim;
  v.intermediate = up.out_dim;
  VisionWorkspace buf(v, (rows + 3) / 4);
  MuseDeviceWorkspace ws(kMuseGlimmerTiny, rows, 1, 256);
  GpuVisionWeights::Layer layer{};
  layer.up = up;
  layer.down = down;
  layer.ub = bias;
  CHECK(!TryVisionMlpPanel(layer, buf, ws, rows, false, stream));
  auto* tile = ws.EnsureExl3Fp16Tile(size_t(up.in_dim) * up.out_dim);
  CHECK(!TryVisionMlpPanel(layer, buf, ws, rows, true, stream));
  auto linear = [&](const MuseLinearRef& lin, const float* input, float* dst) {
    LaunchMuseLinear(lin, input, rows, dst, 0, ws.exl3_xh, ws.exl3_xh_cap_halves, ws.exl3_partial,
                     ws.exl3_partial_cap_floats, stream, false, ws.exl3_done, ws.exl3_done_cap, tile);
  };
  linear(up, x, buf.tmp);
  const int count = rows * up.out_dim;
  VisionEpilogueKernel<<<(count + 255) / 256, 256, 0, stream>>>(buf.tmp, bias, up.out_dim, count, nullptr);
  HIP_OK(hipGetLastError());
  linear(down, buf.tmp, buf.norm);
  const size_t panel = size_t(MusePanelRows(rows)) * up.out_dim;
  std::vector<uint16_t> expected(panel), actual(panel);
  std::vector<float> ref(size_t(rows) * up.in_dim), out(ref.size());
  const size_t bytes = ref.size() * sizeof(float);
  HIP_OK(hipMemcpyAsync(expected.data(), ws.exl3_xh, panel * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipMemcpyAsync(ref.data(), buf.norm, bytes, hipMemcpyDeviceToHost, stream));
  HIP_OK(hipMemcpyAsync(buf.norm, x, bytes, hipMemcpyDeviceToDevice, stream));
  CHECK(TryVisionMlpPanel(layer, buf, ws, rows, false, stream));
  HIP_OK(hipMemcpyAsync(actual.data(), buf.tmp, panel * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipMemcpyAsync(out.data(), buf.norm, bytes, hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  // The sign of transformed zero padding depends on the scale. Check all live halves bit for bit.
  bool matches = true;
  for (size_t i = 0; i < panel; ++i) {
    const size_t row = i / (128 * up.out_dim) * 128 + i / 8 % 128;
    matches &= row < size_t(rows) ? actual[i] == expected[i] : (actual[i] & 0x7fff) == 0;
  }
  CHECK(matches);
  CHECK(out == ref);
}

static void TestPagedReplay(st::Checkpoint& ck, bool exact, hipStream_t stream) {
  auto g = kMuseGlimmerTiny;
  g.max_context = 128;
  const auto dw = UploadMuseCheckpoint(ck, g);
  const auto fmt = exact ? KvFormat::kF32 : KvFormat::kBf16;
  const size_t row = size_t(g.KvDim()) * KvElementBytes(fmt);
  const size_t page_bytes = g.TotalFullLayers() * 2 * 64 * row;
  DeviceArena pool(4 * page_bytes);
  MuseDeviceState flat(g, 128, fmt), paged(g, 128, fmt, true);
  CHECK(paged.kv_arena.capacity == 2 * Align256(g.TotalSlidingLayers() * g.sliding_window * row));
  CHECK(paged.page_table && !paged.full_k && !paged.full_v);
  uint8_t* table[] = {pool.base + page_bytes, pool.base};
  HIP_OK(hipMemcpy(paged.page_table, table, sizeof(table), hipMemcpyHostToDevice));
  MuseVerifyStaging a(g, 3, fmt), b(g, 3, fmt);
  MuseDeviceWorkspace ws(g, 64, 64, dw.lm_head.out_dim);
  MuseForwardGraphs graphs;
  auto check_logits = [&](std::span<const int> tokens) {
    auto run = [&](MuseDeviceState& state, MuseForwardGraphs* cache) {
      return ForwardTokensGpu(dw, tokens, state, ws, false, stream, ForwardLogitsMode::kAllRows,
                              nullptr, {}, nullptr, exact, cache);
    };
    const auto expected = run(flat, nullptr);
    CHECK(run(paged, &graphs) == expected);
  };
  std::vector<int> prefix(62);
  for (int i = 0; i < 62; ++i) prefix[i] = i + 1;
  check_logits(prefix);

  // Repartition live rows on replay, then change the total and require a new graph.
  // Slot zero crosses a page boundary, the other lanes start at different positions.
  for (int batch : {2, 4, 8}) {
    std::deque<MuseDeviceState> others;
    std::deque<MuseVerifyStaging> stages;
    std::vector<MuseDeviceState*> slots{&paged};
    std::vector<MuseVerifyStaging*> staging{&a};
    for (int i = 1; i < batch; ++i) {
      auto& state = others.emplace_back(g, 128, fmt);
      ForwardTokensGpu(dw, std::span(prefix).first(8 + i), state, ws, false, stream,
                       ForwardLogitsMode::kSkipLogits, nullptr, {}, nullptr, exact);
      slots.push_back(&state);
      staging.push_back(&stages.emplace_back(g, 3, fmt));
    }
    MuseForwardGraphs packed;
    auto run = [&](std::span<const int> input, std::span<const int> offsets) {
      EnqueueMuseForwardSlots(dw, input, slots, staging, offsets.empty() ? 3 : 0, ws, false, stream,
                              {}, nullptr, exact, offsets.empty() ? nullptr : &packed, offsets);
      std::vector<float> out(input.size() * g.vocab);
      const size_t width = g.vocab * sizeof(float);
      HIP_OK(hipMemcpy2DAsync(out.data(), width, ws.logits, ws.vocab_stride * sizeof(float),
                              width, input.size(), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      return out;
    };
    const auto tokens = std::span(prefix).first(3 * batch);
    const auto reference = run(tokens, {});
    float worst = 0;
    for (auto [even, odd] : {std::pair{1, 3}, {3, 1}, {2, 3}}) {
      std::vector<int> input, offsets{0};
      for (int i = 0; i < batch; ++i) {
        const int rows = i % 2 ? odd : even;
        const auto lane = tokens.subspan(3 * i, rows);
        input.insert(input.end(), lane.begin(), lane.end());
        offsets.push_back(int(input.size()));
      }
      const auto result = run(input, offsets);
      for (int i = 0; i < batch; ++i) {
        const int rows = offsets[i + 1] - offsets[i];
        CHECK(staging[i]->rows == rows);
        for (int v = 0; v < rows * g.vocab; ++v) {
          const float error = std::abs(result[offsets[i] * g.vocab + v] - reference[3 * i * g.vocab + v]);
          CHECK(error < (exact ? 1e-5f : 2.5e-2f));
          worst = std::max(worst, error);
        }
      }
    }
    const bool capture = !exact && !crucible::NumericsExact();
    CHECK(packed.cache.stats().captures == (capture ? 2 : 0));
    CHECK(packed.cache.stats().replays == (capture ? 1 : 0));
    std::printf("Packed C%d exact=%d max logit delta=%g\n", batch, int(exact), worst);
  }

  // First pass: copy the winning sibling from position 64 to 63. Second pass:
  // replay the same batch and decode graphs after relocating both physical pages.
  crucible::dflash::Tree tree;
  tree.tokens[0] = 17;
  tree.Add(0, 29);
  tree.Add(0, 43);
  const std::vector<crucible::dflash::TreePaths> paths(2, crucible::dflash::Layout(tree));
  const std::vector<int> batch{17, 29, 43, 17, 29, 43};
  for (int pass = 0; pass < 2; ++pass) {
    if (pass) {
      HIP_OK(hipMemcpy(pool.base + 2 * page_bytes, pool.base, 2 * page_bytes, hipMemcpyDeviceToDevice));
      HIP_OK(hipMemset(pool.base, 0xff, 2 * page_bytes));
      for (auto& p : table) p += 2 * page_bytes;
      HIP_OK(hipMemcpy(paged.page_table, table, sizeof(table), hipMemcpyHostToDevice));
    }
    EnqueueMuseForwardSlots(dw, batch, {&flat, &paged}, {&a, &b}, 3, ws, false, stream, {}, &paths, exact, &graphs);
    std::vector<float> logits(batch.size() * ws.vocab_stride);
    HIP_OK(hipMemcpyAsync(logits.data(), ws.logits, logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    for (int i = 0; i < 3; ++i) {
      const float* ref = logits.data() + i * ws.vocab_stride;
      CHECK(std::equal(ref, ref + g.vocab, ref + 3 * ws.vocab_stride));
    }
    CompactTreeGpu(flat, a, {}, 0, paths[0], 2, stream);
    CompactTreeGpu(paged, b, {}, 0, paths[1], 2, stream);
    CommitVerifyPrefixGpu(flat, a, 2, stream);
    CommitVerifyPrefixGpu(paged, b, 2, stream);
    const int next[] = {73 + pass};
    check_logits(next);
  }
  const size_t count = (exact || crucible::NumericsExact()) ? 0 : 2;
  CHECK(graphs.cache.stats().captures == count);
  CHECK(graphs.cache.stats().replays == count);
}

static void RunSuite(const fs::path& base, bool exl3_target, bool exl3_draft, bool force_exact) {
  const char* tag = exl3_target ? (force_exact ? "EXL3-EXACT" : "EXL3-FAST")
                                : (force_exact ? "DENSE-EXACT" : "DENSE-FAST");
  const fs::path tdir = base / (exl3_target ? "target_exl3" : "target_dense");
  const fs::path ddir = base / (exl3_draft ? "draft_exl3" : "draft_dense");
  WriteTinyTarget(tdir, exl3_target);
  WriteTinyDFlash(ddir, exl3_draft);

  const auto g = ParseMuseGlimmerConfigJson((tdir / "config.json").string());
  st::Checkpoint ck(tdir.string());
  const HostModelWeights hw = LoadHostModelWeights(ck, g);
  const MuseDeviceWeights dw = UploadMuseCheckpoint(ck, g);

  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreate(&stream));

  if (!exl3_target) TestPagedReplay(ck, force_exact, stream);

  // 1. CPU vs GPU forward parity over 14 tokens (> sliding_window=8 to exercise SWA wrap-around!).
  std::vector<int> prompt(14);
  for (int i = 0; i < 14; ++i) prompt[size_t(i)] = 5 + ((i * 11) % 200);

  MuseGlimmerCpuState cpu_st(g, 64);
  const auto cpu_logits = ForwardTokensCpu(hw, prompt, cpu_st, /*all_rows=*/true, /*bf16_act=*/false);

  MuseDeviceState gpu_st(g, 64, KvFormat::kF32);
  MuseDeviceWorkspace ws(g, 128, 128, dw.lm_head.out_dim);
  const auto gpu_logits = ForwardTokensGpu(dw, prompt, gpu_st, ws, false, stream,
                                           ForwardLogitsMode::kAllRows, nullptr, {}, nullptr, force_exact);
  const float diff_prefill = MaxAbsDiff(cpu_logits, gpu_logits);
  const float tol = force_exact ? 2e-3f : 2.5e-2f;
  std::printf("[%s] prefill(14 > swa=8) max_abs_diff = %.6f (tol=%.4f)\n", tag, diff_prefill, tol);
  CHECK(diff_prefill < tol);

  // Verify serial decode step matches chunked prefill on GPU.
  MuseDeviceState serial_st(g, 64, KvFormat::kF32);
  std::vector<float> serial_logits;
  for (int tok : prompt) {
    int one[1] = {tok};
    auto r = ForwardTokensGpu(dw, one, serial_st, ws, false, stream,
                              ForwardLogitsMode::kLastRowOnly, nullptr, {}, nullptr, force_exact);
    serial_logits.insert(serial_logits.end(), r.begin(), r.end());
  }
  const float diff_serial = MaxAbsDiff(serial_logits, gpu_logits);
  std::printf("[%s] gpu prefill vs serial max_abs_diff = %.6f\n", tag, diff_serial);
  CHECK(diff_serial < (force_exact ? 1e-4f : 2.5e-2f));

  // 2. Prefix cache capture + restore parity.
  MusePrefixCache cache(64ull * 1024ull * 1024ull);
  std::array<uint8_t, 32> tenant{};
  cache.Capture(tenant, prompt, gpu_st, nullptr, stream);
  HIP_OK(hipStreamSynchronize(stream));
  std::vector<int> ext_prompt = prompt;
  ext_prompt.push_back(42);
  ext_prompt.push_back(77);
  MuseDeviceState cached_st(g, 64, KvFormat::kF32);
  const int restored = cache.RestoreBestPrefix(tenant, ext_prompt, cached_st, nullptr, stream);
  CHECK(restored == 14);
  std::vector<int> suffix = {42, 77};
  const auto cached_logits = ForwardTokensGpu(dw, suffix, cached_st, ws, false, stream,
                                              ForwardLogitsMode::kLastRowOnly, nullptr, {}, nullptr, force_exact);
  const auto cold_logits = ForwardTokensGpu(dw, suffix, gpu_st, ws, false, stream,
                                            ForwardLogitsMode::kLastRowOnly, nullptr, {}, nullptr, force_exact);
  const float diff_cache = MaxAbsDiff(cached_logits, cold_logits);
  std::printf("[%s] prefix cache restore max_abs_diff = %.7f\n", tag, diff_cache);
  CHECK(diff_cache == 0.0f);

  // 3. DFlash2 GPU vs CPU drafter parity + Linear & 31-node Tree speculative verify parity!
  const auto dg = ParseDFlashConfigJson((ddir / "config.json").string(), g);
  const auto cpu_dfw = LoadDFlashWeights((ddir / "model.safetensors").string(), dg);
  const auto gpu_dfw = LoadDFlashDeviceWeights(ddir.string(), g);

  MuseGlimmerCpuState cpu_df_target(g, 64);
  MuseGlimmerDFlashState cpu_dfs(dg);
  std::vector<float> cpu_taps(prompt.size() * size_t(dg.FeatureWidth()));
  CpuTapCapture ccap{dg.target_layer_ids.data(), dg.num_taps, cpu_taps.data(), int(prompt.size())};
  const auto c_pref = ForwardTokensCpu(hw, prompt, cpu_df_target, false, false, &ccap);
  const int anchor = ArgMaxRow(c_pref.data(), g.vocab);
  CommitDFlashContext(cpu_dfw, cpu_taps.data(), int(prompt.size()), 0, &cpu_dfs);
  std::vector<float> cpu_embeds(size_t(dg.block_size) * size_t(dg.hidden));
  for (int b = 0; b < dg.block_size; ++b) {
    const int tok = (b == 0) ? anchor : dg.mask_token_id;
    std::memcpy(cpu_embeds.data() + size_t(b) * dg.hidden,
                hw.embed_tokens.data() + size_t(tok) * dg.hidden,
                size_t(dg.hidden) * sizeof(float));
  }
  const auto cpu_hid = DraftDFlashBlock(cpu_dfw, cpu_dfs, cpu_embeds.data(), int(prompt.size()));
  std::vector<int> cpu_cands(size_t(dg.Proposals()) * size_t(dg.selector_top_k));
  std::vector<float> cpu_unary(cpu_cands.size());
  DFlashCandidates(dg, hw, cpu_hid.data(), dg.Proposals(), cpu_cands.data(), cpu_unary.data());
  const auto cpu_hproj = DFlashSelectorHidden(cpu_dfw, cpu_hid.data(), dg.Proposals());
  const auto cpu_lat = BuildDFlashLattice(cpu_dfw, cpu_hproj.data(), cpu_cands.data(), cpu_unary.data(), dg.Proposals(), anchor);
  std::vector<int> cpu_path(size_t(dg.Proposals())), cpu_drafts(size_t(dg.Proposals()));
  DFlashGreedyWalk(dg, cpu_lat.data(), cpu_cands.data(), dg.Proposals(), cpu_path.data(), cpu_drafts.data());

  const KvFormat kv_fmt = force_exact ? KvFormat::kF32 : KvFormat::kBf16;
  MuseDeviceState gpu_df_target(g, 64, kv_fmt);
  MuseDFlashDeviceState gpu_dfs(dg);
  MuseDFlashDeviceWorkspace df_ws(dg, 64, 4);
  DeviceArena tap_arena(size_t(128) * size_t(dg.FeatureWidth()) * sizeof(float));
  MuseDFlashTapBuffer gcap{&dg, reinterpret_cast<float*>(tap_arena.base), 128};
  const auto g_pref = ForwardTokensGpu(dw, prompt, gpu_df_target, ws, false, stream,
                                       ForwardLogitsMode::kLastRowOnly, nullptr, gcap, nullptr, force_exact);
  const int g_anchor = ArgMaxRow(g_pref.data(), g.vocab);
  CommitDFlashContextGpu(*gpu_dfw, gcap.rows, int(prompt.size()), 0, gpu_dfs, df_ws, stream, force_exact);
  std::vector<int> gpu_cands;
  DFlashProposeOptions popt{};
  popt.max_tokens = dg.Proposals();
  popt.cand_ids = &gpu_cands;
  const auto gpu_drafts = ProposeDFlashBlockGpu(*gpu_dfw, dw, &ws, gpu_dfs, df_ws, g_anchor,
                                                int(prompt.size()), popt, stream, force_exact);
  std::vector<float> gpu_hid(cpu_hid.size());
  HIP_OK(hipMemcpy(gpu_hid.data(), df_ws.hid, gpu_hid.size() * sizeof(float), hipMemcpyDeviceToHost));
  const float hid_diff = MaxAbsDiff(cpu_hid, gpu_hid);
  CHECK(gpu_drafts.size() == cpu_drafts.size());
  if (force_exact) {
    CHECK(g_anchor == anchor);
    CHECK(hid_diff < 5e-2f);
    CHECK(gpu_drafts == cpu_drafts);
  }
  std::printf("[%s] DFlash2 hid_diff=%.6f anchor=%d/%d drafts[0]=%d/%d (match=%d)\n",
              tag, hid_diff, g_anchor, anchor, gpu_drafts[0], cpu_drafts[0], int(gpu_drafts == cpu_drafts));
  std::fflush(stdout);

  // 4. Verify 31-node Tree single-slot AND batched C=4 tree verify against serial AR!
  const auto tree = crucible::dflash::Plan(g_anchor, gpu_drafts, gpu_cands, dg.selector_top_k);
  const auto paths = crucible::dflash::Layout(tree);
  const auto tree_inputs = tree.Inputs();
  MuseVerifyStaging stage(g, crucible::dflash::kTreeRows, kv_fmt);
  const auto tree_logits = ForwardTokensGpu(dw, tree_inputs, gpu_df_target, ws, false, stream,
                                            ForwardLogitsMode::kAllRows, &stage, gcap, &paths, force_exact);

  // Compare tree walk tokens against serial AR starting from the identical post-prefill state!
  auto tree_draw = [&](int row, int) { return ArgMaxRow(tree_logits.data() + size_t(row) * g.vocab, g.vocab); };
  std::vector<int> walk_tokens;
  int walk_accepted = 0;
  const int walk_last = crucible::dflash::Walk(tree, tree_draw, [&](int token, bool matched) {
    walk_tokens.push_back(token);
    walk_accepted += matched ? 1 : 0;
    return int(walk_tokens.size()) >= 16;
  });

  // Run serial AR from a clean identical GPU state to check exact token parity!
  MuseDeviceState ar_st(g, 64, kv_fmt);
  (void)ForwardTokensGpu(dw, prompt, ar_st, ws, false, stream,
                         ForwardLogitsMode::kLastRowOnly, nullptr, {}, nullptr, force_exact);
  std::vector<int> ar_tokens;
  int cur = g_anchor;
  for (size_t step = 0; step < walk_tokens.size(); ++step) {
    int one[1] = {cur};
    auto r = ForwardTokensGpu(dw, one, ar_st, ws, false, stream,
                              ForwardLogitsMode::kLastRowOnly, nullptr, {}, nullptr, force_exact);
    cur = ArgMaxRow(r.data(), g.vocab);
    ar_tokens.push_back(cur);
  }
  if (force_exact) {
    CHECK(walk_tokens == ar_tokens);
  }
  // Compact + commit the tree winning path, then check next decode token matches serial AR!
  CompactTreeGpu(gpu_df_target, stage, gcap, 0, paths, walk_last, stream);
  CommitVerifyPrefixGpu(gpu_df_target, stage, paths.depth[walk_last] + 1, stream);
  int next_in[1] = {walk_tokens.back()};
  const auto post_tree = ForwardTokensGpu(dw, next_in, gpu_df_target, ws, false, stream,
                                          ForwardLogitsMode::kLastRowOnly, nullptr, {}, nullptr, force_exact);
  const auto post_ar = ForwardTokensGpu(dw, next_in, ar_st, ws, false, stream,
                                        ForwardLogitsMode::kLastRowOnly, nullptr, {}, nullptr, force_exact);
  const float post_diff = MaxAbsDiff(post_tree, post_ar);
  std::printf("[%s] 31-node tree walk(%zu toks, acc=%d) post-commit max_diff = %.6f\n",
              tag, walk_tokens.size(), walk_accepted, post_diff);
  if (force_exact) CHECK(post_diff < 1e-5f);
  else CHECK(post_diff < 3e-2f);

  // 5. Batched C=4 tree verify (4 independent slots simultaneously in ONE forward pass!).
  std::vector<std::unique_ptr<MuseDeviceState>> b_states;
  std::vector<std::unique_ptr<MuseVerifyStaging>> b_stages;
  std::vector<MuseDeviceState*> b_st_ptrs;
  std::vector<MuseVerifyStaging*> b_stg_ptrs;
  std::vector<crucible::dflash::TreePaths> b_paths(4, paths);
  std::vector<int> b_tokens;
  for (int b = 0; b < 4; ++b) {
    b_states.push_back(std::make_unique<MuseDeviceState>(g, 64, kv_fmt));
    b_stages.push_back(std::make_unique<MuseVerifyStaging>(g, crucible::dflash::kTreeRows, kv_fmt));
    (void)ForwardTokensGpu(dw, prompt, *b_states.back(), ws, false, stream,
                           ForwardLogitsMode::kSkipLogits, nullptr, {}, nullptr, force_exact);
    b_st_ptrs.push_back(b_states.back().get());
    b_stg_ptrs.push_back(b_stages.back().get());
    b_tokens.insert(b_tokens.end(), tree_inputs.begin(), tree_inputs.end());
  }
  EnqueueMuseForwardSlots(dw, b_tokens, b_st_ptrs, b_stg_ptrs, tree.count, ws, false, stream,
                          gcap, &b_paths, force_exact);
  std::vector<float> slot3_logits(size_t(tree.count) * size_t(g.vocab));
  for (int r = 0; r < tree.count; ++r) {
    HIP_OK(hipMemcpyAsync(slot3_logits.data() + size_t(r) * g.vocab,
                          ws.logits + size_t(3 * tree.count + r) * ws.vocab_stride,
                          size_t(g.vocab) * sizeof(float), hipMemcpyDeviceToHost, stream));
  }
  HIP_OK(hipStreamSynchronize(stream));
  const float b_tree_diff = MaxAbsDiff(slot3_logits, tree_logits);
  std::printf("[%s] batched C=4 tree vs C=1 tree max_abs_diff = %.6f\n", tag, b_tree_diff);
  CHECK(b_tree_diff < (force_exact ? 1e-5f : 2.5e-2f));

  // 6. H1 Regression: Coupled T = 1.0 Gumbel proposal + target verification parity!
  // Verify MuseDFlashWalkKernel uses pos0 = meta.pos[slot] + 1 matching target verify base_pos = state.pos + 1.
  {
    const uint64_t seed = 1337ull;
    const float temp = 1.0f;
    const int pos = int(prompt.size());
    DFlashProposeOptions t1_opt{};
    t1_opt.max_tokens = dg.Proposals();
    t1_opt.temperature = temp;
    t1_opt.seed = seed;
    std::vector<int> t1_cands;
    t1_opt.cand_ids = &t1_cands;
    const auto t1_drafts = ProposeDFlashBlockGpu(*gpu_dfw, dw, &ws, gpu_dfs, df_ws, g_anchor,
                                                 pos, t1_opt, stream, force_exact);
    // Download the GPU lattice scores & verify host keyed Gumbel walk at pos0 = pos + 1 matches t1_drafts EXACTLY!
    const int P = dg.Proposals(), K = dg.selector_top_k;
    std::vector<float> confidence;
    const DFlashBatchSlotReq req{&gpu_dfs, g_anchor, pos, P, temp, seed};
    const auto scored = ProposeDFlashBatchGpu(*gpu_dfw, dw, &ws, {req}, df_ws, stream,
                                              nullptr, nullptr, force_exact, nullptr, &confidence);
    CHECK(scored.front() == t1_drafts);
    std::vector<float> h_lat(size_t(P) * size_t(K) * size_t(K));
    HIP_OK(hipMemcpy(h_lat.data(), df_ws.lattice, h_lat.size() * sizeof(float), hipMemcpyDeviceToHost));
    int prev = 0;
    for (int e = 0; e < P; ++e) {
      const float* row = h_lat.data() + (size_t(e) * K + size_t(prev)) * K;
      float mx = -INFINITY;
      for (int c = 0; c < K; ++c) mx = std::max(mx, row[c]);
      double best_rate = -1.0;
      int best_tok = -1, best_rank = 0;
      for (int c = 0; c < K; ++c) {
        const int cid = t1_cands[size_t(e * K + c)];
        const double u = crucible::sampling::KeyedUniform(seed, uint64_t(pos) + 1u + uint64_t(e), cid);
        const double rate = double(std::exp((row[c] - mx) / temp)) / -std::log(u);
        if (rate > best_rate || (rate == best_rate && cid < best_tok)) {
          best_rate = rate;
          best_tok = cid;
          best_rank = c;
        }
      }
      CHECK(t1_drafts[size_t(e)] == best_tok);
      double sum = 0;
      for (int c = 0; c < K; ++c) sum += std::exp((row[c] - mx) / temp);
      CHECK(std::abs(confidence[e] - std::exp((row[best_rank] - mx) / temp) / sum) < 1e-5);
      prev = best_rank;
    }

    // Verify coupled T = 1.0 target tree verification matches serial T = 1.0 keyed-Gumbel AR token-for-token!
    const auto t1_tree = crucible::dflash::Plan(g_anchor, t1_drafts, t1_cands, K);
    const auto t1_paths = crucible::dflash::Layout(t1_tree);
    MuseDeviceState t1_st(g, 64, kv_fmt), t1_ar(g, 64, kv_fmt);
    (void)ForwardTokensGpu(dw, prompt, t1_st, ws, false, stream,
                           ForwardLogitsMode::kSkipLogits, nullptr, {}, nullptr, force_exact);
    (void)ForwardTokensGpu(dw, prompt, t1_ar, ws, false, stream,
                           ForwardLogitsMode::kSkipLogits, nullptr, {}, nullptr, force_exact);
    MuseVerifyStaging t1_stage(g, crucible::dflash::kTreeRows, kv_fmt);
    EnqueueMuseForwardSingle(dw, t1_tree.Inputs(), t1_st, ws, false, stream,
                             ForwardLogitsMode::kAllRows, &t1_stage, {}, &t1_paths, force_exact);
    std::vector<uint64_t> seeds(size_t(t1_tree.count), seed);
    std::vector<uint64_t> positions(size_t(t1_tree.count));
    std::vector<float> temps(size_t(t1_tree.count), temp);
    for (int i = 0; i < t1_tree.count; ++i) positions[size_t(i)] = uint64_t(pos) + 1u + uint64_t(t1_paths.depth[i]);
    const auto t1_drawn = SampleMuseLogitsGpu(ws, t1_tree.count, g.vocab, dw.lm_head.out_dim,
                                              seeds.data(), positions.data(), temps.data(), true, stream);
    std::vector<int> t1_walk_toks;
    (void)crucible::dflash::Walk(t1_tree, [&](int row, int) { return t1_drawn[size_t(row)]; },
                                 [&](int tok, bool) { t1_walk_toks.push_back(tok); return false; });
    std::vector<int> t1_ar_toks;
    int cur = g_anchor;
    for (size_t step = 0; step < t1_walk_toks.size(); ++step) {
      int one[1] = {cur};
      EnqueueMuseForwardSingle(dw, one, t1_ar, ws, false, stream,
                               ForwardLogitsMode::kAllRows, nullptr, {}, nullptr, force_exact);
      const uint64_t p_ar = uint64_t(pos) + 1u + uint64_t(step);
      const auto d_ar = SampleMuseLogitsGpu(ws, 1, g.vocab, dw.lm_head.out_dim, &seed, &p_ar, &temp, true, stream);
      cur = d_ar[0];
      t1_ar_toks.push_back(cur);
    }
    if (force_exact) CHECK(t1_walk_toks == t1_ar_toks);
    std::printf("[%s] H1 coupled T=1.0 walk(%zu toks) == serial T=1.0 AR (match=%d)\n",
                tag, t1_walk_toks.size(), int(t1_walk_toks == t1_ar_toks));
  }

  // 7. M1 Regression: CommitDFlashContextBatchGpu fallback when total_rows exceeds small commit workspace!
  {
    MuseDFlashDeviceWorkspace small_ws(dg, /*commit_rows=*/6, /*batch=*/2);
    MuseDFlashDeviceState st_a(dg), st_b(dg);
    std::vector<DFlashBatchCommitReq> creqs = {
        {&st_a, 0, 5, 0},
        {&st_b, 5, 5, 0},  // combined 10 > small_ws.max_commit_rows=6 -> triggers safe per-slot fallback!
    };
    CommitDFlashContextBatchGpu(*gpu_dfw, gcap.rows, creqs, small_ws, stream);
    HIP_OK(hipStreamSynchronize(stream));
    CHECK(st_a.end == 5 && st_b.end == 5);
  }

  // 8. M4 Regression: Drafter output_multiplier + final_logit_softcap on GPU matches CPU DFlashCandidates!
  if (force_exact) {
    MuseDFlashDeviceWeights* orig = gpu_dfw.get();
    orig->geom.output_multiplier = 0.5f;
    orig->geom.final_logit_softcap = 10.0f;
    std::vector<int> sc_gpu_cands;
    DFlashProposeOptions sopt{};
    sopt.max_tokens = dg.Proposals();
    sopt.cand_ids = &sc_gpu_cands;
    (void)ProposeDFlashBlockGpu(*orig, dw, &ws, gpu_dfs, df_ws, g_anchor, int(prompt.size()), sopt, stream, true);
    auto dg_scaled = dg;
    dg_scaled.output_multiplier = 0.5f;
    dg_scaled.final_logit_softcap = 10.0f;
    std::vector<int> sc_cpu_cands(size_t(dg.Proposals()) * size_t(dg.selector_top_k));
    std::vector<float> sc_cpu_unary(sc_cpu_cands.size());
    DFlashCandidates(dg_scaled, hw, cpu_hid.data(), dg.Proposals(), sc_cpu_cands.data(), sc_cpu_unary.data());
    std::vector<float> sc_gpu_unary(sc_cpu_unary.size());
    HIP_OK(hipMemcpy(sc_gpu_unary.data(), df_ws.unary, sc_gpu_unary.size() * sizeof(float), hipMemcpyDeviceToHost));
    const float udiff = MaxAbsDiff(sc_cpu_unary, sc_gpu_unary);
    std::printf("[%s] M4 drafter softcap unary max_abs_diff = %.6f\n", tag, udiff);
    CHECK(udiff < 5e-2f);
    orig->geom.output_multiplier = 1.0f;
    orig->geom.final_logit_softcap = 0.0f;
  }

  // 9. Fast-mode HIP Graph replay parity (single-slot AR, multi-slot C=4, and DFlash2 proposal).
  if (!force_exact) {
    // CRUCIBLE_EXACT=1 turns the graph path off for the whole process, so each count must then be zero.
    const uint64_t graphs_on = crucible::NumericsExact() ? 0 : 1;
    MuseForwardGraphs fgraphs;
    MuseDFlashGraphs dgraphs;
    MuseDeviceState st_eager(g, 64, kv_fmt), st_graph(g, 64, kv_fmt);
    (void)ForwardTokensGpu(dw, prompt, st_eager, ws, false, stream, ForwardLogitsMode::kLastRowOnly, nullptr, {}, nullptr, false, nullptr);
    (void)ForwardTokensGpu(dw, prompt, st_graph, ws, false, stream, ForwardLogitsMode::kLastRowOnly, nullptr, {}, nullptr, false, &fgraphs);
    for (int step = 0; step < 4; ++step) {
      int tok[1] = {(11 + step * 7) % g.vocab};
      const auto le = ForwardTokensGpu(dw, tok, st_eager, ws, false, stream, ForwardLogitsMode::kAllRows, nullptr, {}, nullptr, false, nullptr);
      const auto lg = ForwardTokensGpu(dw, tok, st_graph, ws, false, stream, ForwardLogitsMode::kAllRows, nullptr, {}, nullptr, false, &fgraphs);
      CHECK(MaxAbsDiff(le, lg) == 0.0f);
    }
    CHECK(fgraphs.cache.stats().captures == graphs_on);
    CHECK(fgraphs.cache.stats().replays == 3 * graphs_on);
    fgraphs.EvictKvArena(st_graph.kv_arena.base);
    CHECK(fgraphs.cache.size() == 0);

    // DFlash2 proposal graph replay parity across 2 consecutive positions.
    DFlashProposeOptions gopt{};
    gopt.max_tokens = dg.Proposals();
    for (int step = 0; step < 2; ++step) {
      const auto pe = ProposeDFlashBlockGpu(*gpu_dfw, dw, &ws, gpu_dfs, df_ws, g_anchor + step, int(prompt.size()), gopt, stream, false, nullptr);
      const auto pg = ProposeDFlashBlockGpu(*gpu_dfw, dw, &ws, gpu_dfs, df_ws, g_anchor + step, int(prompt.size()), gopt, stream, false, &dgraphs);
      CHECK(pe == pg);
    }
    CHECK(dgraphs.cache.stats().captures == graphs_on);
    CHECK(dgraphs.cache.stats().replays == graphs_on);
    dgraphs.EvictRingArena(gpu_dfs.arena.base);
    CHECK(dgraphs.cache.size() == 0);
    std::printf("[%s] Check 9 HIP Graph replay parity (AR + DFlash2) OK\n", tag);
  }

  // 10. Fast-mode FrontTile EXL3 kernels (FrontDecode R=1,2,3,4; FrontWmmaSplit R=16,17,32; FrontWmmaWide R=64;
  //     Expand+TileProduct R=193,256,257 + fused SiluMulPackPanel + multi-job count=2,4 + M2 FP16 outlier clamp)
  //     across all K in {3, 35, 4, 5, 6} vs exact GEMV!
  if (exl3_target && !force_exact) {
    const int k_list[5] = {3, 35, 4, 5, 6};
    const int r_list[] = {1, 2, 3, 4, 5, 16, 17, 32, 33, 64, 65, 124, 128, 129, 193, 257};
    const int in_d = 512, out_d = 256, front_s = 2;
    const int max_r = 257;
    const int max_panel_r = MusePanelRows(max_r);  // 384 (covers non-128-multiple tail rows)
    std::vector<float> h_x(size_t(max_r) * size_t(in_d)), h_u(size_t(max_r) * size_t(in_d));
    uint32_t s = 0x51a7u;
    for (size_t i = 0; i < h_x.size(); ++i) {
      s = s * 1664525u + 1013904223u;
      h_x[i] = (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * 0.5f;
      s = s * 1664525u + 1013904223u;
      h_u[i] = (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * 0.5f;
    }
    DeviceArena test_arena(96u * 1024u * 1024u);
    float* d_x = test_arena.UploadVector(h_x);
    float* d_u = test_arena.UploadVector(h_u);
    float* d_y_fast = reinterpret_cast<float*>(test_arena.AllocBytes(size_t(max_r) * size_t(out_d) * sizeof(float)));
    float* d_y_exact = reinterpret_cast<float*>(test_arena.AllocBytes(size_t(max_r) * size_t(out_d) * sizeof(float)));
    const size_t xh_cap = size_t(4) * size_t(max_panel_r) * size_t(in_d);
    __half* d_xh = reinterpret_cast<__half*>(test_arena.AllocBytes(xh_cap * sizeof(__half)));
    const size_t part_cap = size_t(front_s) * 32u * size_t(out_d) * 4u;
    float* d_part = reinterpret_cast<float*>(test_arena.AllocBytes(part_cap * sizeof(float)));
    unsigned* d_done = reinterpret_cast<unsigned*>(test_arena.AllocBytes(64u * sizeof(unsigned)));
    uint16_t* d_fp16 = reinterpret_cast<uint16_t*>(test_arena.AllocBytes(size_t(in_d) * size_t(out_d) * sizeof(uint16_t)));
    HIP_OK(hipMemset(d_done, 0, 64u * sizeof(unsigned)));

    for (int ki = 0; ki < 5; ++ki) {
      const int K = k_list[ki];
      const int words_u16 = crucible::TileDwords(K) * 2;
      const size_t n_u16 = size_t(in_d / 16) * size_t(out_d / 16) * size_t(words_u16);
      std::vector<uint8_t> raw_t(n_u16 * 2);
      for (size_t i = 0; i < n_u16; ++i) {
        s = s * 1664525u + 1013904223u;
        const uint16_t w = uint16_t(s >> 16);
        std::memcpy(raw_t.data() + i * 2, &w, 2);
      }
      std::vector<uint16_t> suh(static_cast<size_t>(in_d));
      std::vector<uint16_t> svh(static_cast<size_t>(out_d));
      for (int i = 0; i < in_d; ++i) suh[size_t(i)] = F32ToF16((i & 1) ? 0.13f : -0.11f);
      for (int o = 0; o < out_d; ++o) svh[size_t(o)] = F32ToF16((o & 1) ? 0.15f : -0.12f);
      DeviceArena w_arena(Exl3MatrixBytes(in_d, out_d, K) + 4096u);
      const MuseLinearRef lin = UploadExl3Linear(w_arena, raw_t.data(), suh.data(), svh.data(), in_d, out_d, K, front_s);

      for (int R : r_list) {
        LaunchMuseLinear<false>(lin, d_x, R, d_y_exact, out_d, d_xh, xh_cap, d_part, part_cap, stream,
                                /*force_exact=*/true);
        LaunchMuseLinear<false>(lin, d_x, R, d_y_fast, out_d, d_xh, xh_cap, d_part, part_cap, stream,
                                /*force_exact=*/false, d_done, 64u, (R >= 192) ? d_fp16 : nullptr);
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<float> ye(size_t(R) * size_t(out_d)), yf(size_t(R) * size_t(out_d));
        HIP_OK(hipMemcpy(ye.data(), d_y_exact, ye.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(yf.data(), d_y_fast, yf.size() * sizeof(float), hipMemcpyDeviceToHost));
        const float d = MaxAbsDiff(ye, yf);
        if (d >= 5e-3f) {
          std::fprintf(stderr, "Check 10 K=%d R=%d max_abs_diff=%.6f\n", K, R, d);
        }
        CHECK(d < 5e-3f);
        if (K == 6 && R == 257 && !crucible::NumericsExact()) {
          // A 257-row scratch area fits the input but not its padded panel. The first 256 rows
          // must still use the expansion tile, just like a full chunk of the vision MLP.
          HIP_OK(hipMemsetAsync(d_fp16, 0, size_t(in_d) * out_d * sizeof(uint16_t), stream));
          HIP_OK(hipMemsetAsync(d_y_fast, 0xff, yf.size() * sizeof(float), stream));
          LaunchMuseLinear(lin, d_x, R, d_y_fast, out_d, d_xh, size_t(R) * in_d, d_part, part_cap, stream,
                           false, d_done, 64u, d_fp16);
          std::vector<uint16_t> tile(in_d * out_d);
          HIP_OK(hipMemcpyAsync(tile.data(), d_fp16, tile.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
          HIP_OK(hipMemcpyAsync(yf.data(), d_y_fast, yf.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
          HIP_OK(hipStreamSynchronize(stream));
          CHECK(std::ranges::any_of(tile, [](uint16_t x) { return x != 0; }));
          CHECK(std::ranges::all_of(yf, [](float x) { return std::isfinite(x); }));
          CHECK(MaxAbsDiff(ye, yf) < 5e-3f);
        }
        if (R == 5 || R == 17 || R == 32 || R == 64) {
          // A one-float shortfall must still use packed WMMA, even below 33 rows.
          const size_t short_cap = size_t(front_s) * R * out_d - 1;
          HIP_OK(hipMemsetAsync(d_y_fast, 0xff, yf.size() * sizeof(float), stream));
          LaunchMuseLinear<false>(lin, d_x, R, d_y_fast, out_d, d_xh, xh_cap, d_part, short_cap, stream,
                                  false, d_done, 64u);
          HIP_OK(hipStreamSynchronize(stream));
          HIP_OK(hipMemcpy(yf.data(), d_y_fast, yf.size() * sizeof(float), hipMemcpyDeviceToHost));
          CHECK(std::all_of(yf.begin(), yf.end(), [](float v) { return std::isfinite(v); }));
          CHECK(MaxAbsDiff(ye, yf) < 5e-3f);
        }
      }

      if (K == 6 && !crucible::NumericsExact()) {
        DeviceArena down_arena(Exl3MatrixBytes(out_d, in_d, K) + 4096u);
        const auto down = UploadExl3Linear(down_arena, raw_t.data(), svh.data(), suh.data(), out_d, in_d, K, front_s);
        CheckVisionMlp(lin, down, d_x, d_u, max_r, stream);
      }

      // Fused MuseSiluMulPackPanelKernel + LaunchMuseExpandTileProduct vs exact SiluMul + GEMV at R=257 (non-multiple).
      std::vector<float> h_silu(size_t(max_r) * size_t(in_d));
      for (size_t i = 0; i < h_silu.size(); ++i) {
        const float gx = h_x[i];
        h_silu[i] = (gx / (1.0f + std::exp(-gx))) * h_u[i];
      }
      DeviceArena s_arena(Align256(h_silu.size() * sizeof(float)) + 4096u);
      float* d_silu = s_arena.UploadVector(h_silu);
      LaunchMuseLinear<false>(lin, d_silu, max_r, d_y_exact, out_d, d_xh, xh_cap, d_part, part_cap, stream,
                              /*force_exact=*/true);
      MuseSiluMulPackPanelKernel<<<dim3(in_d / 128, MusePanelRows(max_r) / 16), 256, 0, stream>>>(
          d_x, d_u, lin.suh, reinterpret_cast<crucible::U32x4*>(d_xh), in_d, max_r, false);
      LaunchMuseExpandTileProduct<false>(lin.tiles, lin.svh, K, front_s, in_d, out_d, out_d, max_r,
                                         reinterpret_cast<const uint16_t*>(d_xh), d_fp16, d_y_fast, stream);
      HIP_OK(hipStreamSynchronize(stream));
      std::vector<float> ye(size_t(max_r) * size_t(out_d)), yf(size_t(max_r) * size_t(out_d));
      HIP_OK(hipMemcpy(ye.data(), d_y_exact, ye.size() * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(yf.data(), d_y_fast, yf.size() * sizeof(float), hipMemcpyDeviceToHost));
      const float sd = MaxAbsDiff(ye, yf);
      if (sd >= 5e-3f) {
        std::fprintf(stderr, "Check 10 SiluMulPackPanel K=%d max_abs_diff=%.6f\n", K, sd);
      }
      CHECK(sd < 5e-3f);

      // FP16 HalfOut TileProduct + fused MuseSiluMulHalfPackPanelKernel parity at R=257.
      std::vector<__half> h_xh(h_x.size()), h_uh(h_u.size());
      for (size_t i = 0; i < h_x.size(); ++i) {
        h_xh[i] = __float2half(h_x[i]);
        h_uh[i] = __float2half(h_u[i]);
      }
      DeviceArena h_arena(Align256(h_xh.size() * sizeof(__half)) * 2u + 4096u);
      __half* d_xh_in = h_arena.UploadVector(h_xh);
      __half* d_uh_in = h_arena.UploadVector(h_uh);
      MuseSiluMulHalfPackPanelKernel<<<dim3(in_d / 128, MusePanelRows(max_r) / 16), 256, 0, stream>>>(
          d_xh_in, d_uh_in, lin.suh, reinterpret_cast<crucible::U32x4*>(d_xh), in_d, max_r, false);
      LaunchMuseExpandTileProduct<false, /*HalfOut=*/true>(
          lin.tiles, lin.svh, K, front_s, in_d, out_d, out_d, max_r,
          reinterpret_cast<const uint16_t*>(d_xh), d_fp16, d_y_fast, stream);
      HIP_OK(hipStreamSynchronize(stream));
      std::vector<__half> yh_out(size_t(max_r) * size_t(out_d));
      HIP_OK(hipMemcpy(yh_out.data(), d_y_fast, yh_out.size() * sizeof(__half), hipMemcpyDeviceToHost));
      for (size_t i = 0; i < yh_out.size(); ++i) yf[i] = __half2float(yh_out[i]);
      const float hd = MaxAbsDiff(ye, yf);
      if (hd >= 1e-2f) {
        std::fprintf(stderr, "Check 10 SiluMulHalfPackPanel+HalfOut K=%d max_abs_diff=%.6f\n", K, hd);
      }
      CHECK(hd < 1e-2f);
    }

    // L1: Multi-job FrontTile batches (count=2 like mlp_gu, count=4 like QKVGate with mixed out_dims)
    // across non-tile-multiple R in {1, 3, 17, 64, 193, 257}.
    {
      const int K = 4;
      const int dims4[4] = {256, 128, 128, 256};
      DeviceArena mj_arena(32u * 1024u * 1024u);
      MuseLinearRef lins[4];
      float* yf_ptrs[4];
      float* ye_ptrs[4];
      for (int j = 0; j < 4; ++j) {
        const int od = dims4[j];
        const size_t n_u16 = size_t(in_d / 16) * size_t(od / 16) * size_t(crucible::TileDwords(K) * 2);
        std::vector<uint8_t> raw_t(n_u16 * 2);
        for (size_t i = 0; i < n_u16; ++i) {
          s = s * 1664525u + 1013904223u;
          const uint16_t w = uint16_t(s >> 16);
          std::memcpy(raw_t.data() + i * 2, &w, 2);
        }
        std::vector<uint16_t> suh(static_cast<size_t>(in_d)), svh(static_cast<size_t>(od));
        for (int i = 0; i < in_d; ++i) suh[size_t(i)] = F32ToF16(((i + j) & 1) ? 0.12f : -0.10f);
        for (int o = 0; o < od; ++o) svh[size_t(o)] = F32ToF16(((o + j) & 1) ? 0.14f : -0.11f);
        lins[j] = UploadExl3Linear(mj_arena, raw_t.data(), suh.data(), svh.data(), in_d, od, K, front_s);
        yf_ptrs[j] = reinterpret_cast<float*>(mj_arena.AllocBytes(size_t(max_r) * size_t(od) * sizeof(float)));
        ye_ptrs[j] = reinterpret_cast<float*>(mj_arena.AllocBytes(size_t(max_r) * size_t(od) * sizeof(float)));
      }
      const int batch_r[] = {1, 3, 17, 64, 124, 128, 193, 257};
      for (int count : {2, 4}) {
        for (int R : batch_r) {
          MuseExl3Batch bf{}, be{};
          for (int j = 0; j < count; ++j) {
            bf.Add(lins[j], d_x, yf_ptrs[j]);
            be.Add(lins[j], d_x, ye_ptrs[j]);
          }
          LaunchMuseExl3Batch<false>(be, R, d_xh, xh_cap, d_part, part_cap, stream, /*force_exact=*/true);
          LaunchMuseExl3Batch<false>(bf, R, d_xh, xh_cap, d_part, part_cap, stream, /*force_exact=*/false,
                                     d_done, 64u, (R >= 192) ? d_fp16 : nullptr);
          HIP_OK(hipStreamSynchronize(stream));
          for (int j = 0; j < count; ++j) {
            const int od = dims4[j];
            std::vector<float> ye(size_t(R) * size_t(od)), yf(size_t(R) * size_t(od));
            HIP_OK(hipMemcpy(ye.data(), ye_ptrs[j], ye.size() * sizeof(float), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(yf.data(), yf_ptrs[j], yf.size() * sizeof(float), hipMemcpyDeviceToHost));
            const float d = MaxAbsDiff(ye, yf);
            if (d >= 5e-3f) {
              std::fprintf(stderr, "Check 10 multi-job count=%d job=%d R=%d max_abs_diff=%.6f\n", count, j, R, d);
            }
            CHECK(d < 5e-3f);
          }
        }
      }
    }

    // M2 regression: MLP outlier values beyond FP16 max (-70000 / +70000) in MuseTileProductKernel<HalfOut=true>
    // must clamp to [-65504, 65504] so MuseSiluMulHalfPackPanelKernel never produces -inf / NaN.
    {
      const int K = 4, R_out = 193;
      const size_t n_u16 = size_t(in_d / 16) * size_t(out_d / 16) * size_t(crucible::TileDwords(K) * 2);
      std::vector<uint8_t> raw_t(n_u16 * 2);
      for (size_t i = 0; i < n_u16; ++i) {
        s = s * 1664525u + 1013904223u;
        const uint16_t w = uint16_t(s >> 16);
        std::memcpy(raw_t.data() + i * 2, &w, 2);
      }
      std::vector<uint16_t> suh(static_cast<size_t>(in_d), F32ToF16(10.0f));
      std::vector<uint16_t> svh(static_cast<size_t>(out_d), F32ToF16(4000.0f));
      std::vector<float> h_big(size_t(R_out) * size_t(in_d));
      for (size_t i = 0; i < h_big.size(); ++i) h_big[i] = h_x[i] * 50.0f;
      DeviceArena m2_arena(16u * 1024u * 1024u);
      const MuseLinearRef lin = UploadExl3Linear(m2_arena, raw_t.data(), suh.data(), svh.data(), in_d, out_d, K, front_s);
      float* d_big = m2_arena.UploadVector(h_big);
      LaunchMuseLinear<false>(lin, d_big, R_out, d_y_exact, out_d, d_xh, xh_cap, d_part, part_cap, stream,
                              /*force_exact=*/true);
      MusePanelInScales4 sc1{};
      sc1.count = 1;
      sc1.in_scales[0] = lin.suh;
      MusePackPanelBatchKernel<<<dim3(in_d / 128, MusePanelRows(R_out) / 16), 256, 0, stream>>>(
          d_big, sc1, reinterpret_cast<crucible::U32x4*>(d_xh), in_d, R_out);
      LaunchMuseExpandTileProduct<false, /*HalfOut=*/true>(
          lin.tiles, lin.svh, K, front_s, in_d, out_d, out_d, R_out,
          reinterpret_cast<const uint16_t*>(d_xh), d_fp16, d_y_fast, stream);
      HIP_OK(hipStreamSynchronize(stream));

      std::vector<float> ye(size_t(R_out) * size_t(out_d));
      std::vector<__half> yh(size_t(R_out) * size_t(out_d));
      HIP_OK(hipMemcpy(ye.data(), d_y_exact, ye.size() * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(yh.data(), d_y_fast, yh.size() * sizeof(__half), hipMemcpyDeviceToHost));
      float min_e = 0.0f, max_e = 0.0f;
      for (float v : ye) {
        min_e = std::min(min_e, v);
        max_e = std::max(max_e, v);
      }
      CHECK(min_e < -70000.0f && max_e > 70000.0f);
      for (__half hv : yh) {
        const float fv = __half2float(hv);
        CHECK(std::isfinite(fv) && fv >= -65504.0f && fv <= 65504.0f);
      }

      // Feed clamped FP16 outliers (including -65504.0f) into MuseSiluMulHalfPackPanelKernel -> must stay finite.
      std::vector<__half> h_u_finite(size_t(R_out) * size_t(out_d), __float2half(1.0f));
      __half* d_u_fin = m2_arena.UploadVector(h_u_finite);
      std::vector<uint16_t> suh_out(static_cast<size_t>(out_d), F32ToF16(0.01f));
      const __half* d_suh_out = reinterpret_cast<const __half*>(m2_arena.UploadVector(suh_out));
      MuseSiluMulHalfPackPanelKernel<<<dim3(out_d / 128, MusePanelRows(R_out) / 16), 256, 0, stream>>>(
          reinterpret_cast<const __half*>(d_y_fast), d_u_fin, d_suh_out,
          reinterpret_cast<crucible::U32x4*>(d_xh), out_d, R_out, false);
      HIP_OK(hipStreamSynchronize(stream));
      std::vector<__half> panel_out(size_t(MusePanelRows(R_out)) * size_t(out_d));
      HIP_OK(hipMemcpy(panel_out.data(), d_xh, panel_out.size() * sizeof(__half), hipMemcpyDeviceToHost));
      for (__half pv : panel_out) {
        CHECK(std::isfinite(__half2float(pv)));
      }

      // MG-FP-03: the clamp limits finite outliers only. A NaN in the MLP input stays NaN in the half output, so the
      // sampler guards see the fault; fminf/fmaxf turned it into a finite -65504.
      const int nan_rows[3] = {5, 130, R_out - 1};
      std::vector<float> h_nan = h_big;
      for (int r : nan_rows) h_nan[size_t(r) * size_t(in_d) + 3] = std::numeric_limits<float>::quiet_NaN();
      HIP_OK(hipMemcpy(d_big, h_nan.data(), h_nan.size() * sizeof(float), hipMemcpyHostToDevice));
      MusePackPanelBatchKernel<<<dim3(in_d / 128, MusePanelRows(R_out) / 16), 256, 0, stream>>>(
          d_big, sc1, reinterpret_cast<crucible::U32x4*>(d_xh), in_d, R_out);
      LaunchMuseExpandTileProduct<false, /*HalfOut=*/true>(
          lin.tiles, lin.svh, K, front_s, in_d, out_d, out_d, R_out,
          reinterpret_cast<const uint16_t*>(d_xh), d_fp16, d_y_fast, stream);
      HIP_OK(hipStreamSynchronize(stream));
      std::vector<__half> yn(yh.size());
      HIP_OK(hipMemcpy(yn.data(), d_y_fast, yn.size() * sizeof(__half), hipMemcpyDeviceToHost));
      size_t nan_lost = 0, clean_changed = 0;
      for (int r = 0; r < R_out; ++r) {
        const bool poisoned = std::find(std::begin(nan_rows), std::end(nan_rows), r) != std::end(nan_rows);
        for (int c = 0; c < out_d; ++c) {
          const size_t at = size_t(r) * size_t(out_d) + size_t(c);
          const float got = __half2float(yn[at]);
          if (poisoned) nan_lost += std::isnan(got) ? 0u : 1u;
          else clean_changed += (got == __half2float(yh[at])) ? 0u : 1u;
        }
      }
      if (nan_lost != 0 || clean_changed != 0) {
        std::fprintf(stderr, "Check 10 MG-FP-03: %zu NaN outputs became finite, %zu clean outputs changed\n", nan_lost,
                     clean_changed);
      }
      CHECK(nan_lost == 0);
      CHECK(clean_changed == 0);
    }
    std::printf("[%s] Check 10 FrontTile EXL3 (K=3,35,4,5,6; R=1..257, multi-job, SiluMulHalf + M2 clamp + NaN) OK\n",
                tag);

    // 11. GQA-4 Flash-Attention Prefill kernel parity vs MuseAttnExactKernel (both SWA and Full, q_heads=8, kv_heads=2).
    {
      constexpr int QH = 8, KVH = 2, HD = 128, R_PF = 48, PRE = 24, SW = 32, SWA_CAP = 32;
      const float sc = 3.87f / std::sqrt(float(HD));
      std::vector<float> hq(size_t(R_PF) * QH * HD), hg(size_t(R_PF) * QH * HD);
      std::vector<float> hwk(size_t(R_PF) * KVH * HD), hwv(size_t(R_PF) * KVH * HD);
      std::vector<uint16_t> hkk(size_t(PRE + R_PF) * KVH * HD), hkv(size_t(PRE + R_PF) * KVH * HD);
      uint32_t ps = 0x7713u;
      auto next_f = [&]() {
        ps = ps * 1664525u + 1013904223u;
        return (float(int32_t(ps >> 8)) / float(1 << 23) - 1.0f) * 0.4f;
      };
      for (float& v : hq) v = next_f();
      for (float& v : hg) v = next_f();
      for (size_t i = 0; i < hkk.size(); ++i) {
        hkk[i] = crucible::exl3_host::F32ToBf16Bits(next_f());
        hkv[i] = crucible::exl3_host::F32ToBf16Bits(next_f());
      }
      for (size_t i = 0; i < hwk.size(); ++i) {
        hwk[i] = crucible::exl3_host::Bf16BitsToF32(hkk[size_t(PRE) * KVH * HD + i]);
        hwv[i] = crucible::exl3_host::Bf16BitsToF32(hkv[size_t(PRE) * KVH * HD + i]);
      }
      DeviceArena aa(16u * 1024u * 1024u);
      float* dq = aa.UploadVector(hq);
      float* dg_a = aa.UploadVector(hg);
      float* dwk = aa.UploadVector(hwk);
      float* dwv = aa.UploadVector(hwv);
      uint16_t* dkk = aa.UploadVector(hkk);
      uint16_t* dkv = aa.UploadVector(hkv);
      const MuseKvView<uint16_t> flat{dkk, dkv};
      GuardedPageTables tables;
      const auto paged = PagedCopy(aa, tables, flat, PRE + R_PF, KVH * HD);
      float* dout_e = reinterpret_cast<float*>(aa.AllocBytes(hq.size() * sizeof(float)));
      float* dout_f = reinterpret_cast<float*>(aa.AllocBytes(hq.size() * sizeof(float)));

      for (int full_i = 0; full_i < 3; ++full_i) {
        const bool is_f = full_i != 0;
        MuseAttnExactKernel<uint16_t><<<dim3(QH, R_PF), 32, 0, stream>>>(
            dq, dg_a, flat, {}, is_f ? nullptr : dwk, is_f ? nullptr : dwv,
            QH, KVH, HD, sc, PRE, SWA_CAP, SW, is_f, false, dout_e, nullptr);
        MuseAttnPrefillGqa4Kernel<uint16_t><<<dim3((R_PF + 15) / 16, QH / 4), 128, 0, stream>>>(
            dq, dg_a, full_i == 2 ? paged : flat, is_f ? nullptr : dwk, is_f ? nullptr : dwv,
            R_PF, PRE, QH, KVH, sc, SW, SWA_CAP, is_f, false, dout_f);
        HIP_OK(hipStreamSynchronize(stream));
        std::vector<float> oe(hq.size()), of(hq.size());
        HIP_OK(hipMemcpy(oe.data(), dout_e, oe.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(of.data(), dout_f, of.size() * sizeof(float), hipMemcpyDeviceToHost));
        const float ad = MaxAbsDiff(oe, of);
        if (ad >= 5e-3f) std::fprintf(stderr, "Check 11 Gqa4 full=%d max_abs_diff=%.6f\n", int(is_f), ad);
        CHECK(ad < 5e-3f);
      }
      std::printf("[%s] Check 11 GQA-4 Flash-Attention Prefill parity (SWA + Full) OK\n", tag);
    }
  }

  // 12. C2 Regression: Post-decode turn-end KV capture + restore parity (AR + 31-node DFlash2 Tree,
  //     crossing SWA wrap-around > sliding_window=8, exact 0.0000000 in exact mode!).
  {
    MusePrefixCache turn_cache(64ull * 1024ull * 1024ull);
    const std::vector<int> p1 = {5, 16, 27, 38, 49, 60};
    MuseDeviceState ar_t1(g, 64, kv_fmt);
    MuseDFlashDeviceState ar_df1(dg);
    auto ar_l = ForwardTokensGpu(dw, p1, ar_t1, ws, false, stream,
                                 ForwardLogitsMode::kLastRowOnly, nullptr, gcap, nullptr, force_exact);
    CommitDFlashContextGpu(*gpu_dfw, gcap.rows, int(p1.size()), 0, ar_df1, df_ws, stream, force_exact);
    int cur_tok = ArgMaxRow(ar_l.data(), g.vocab);
    std::vector<int> ar_kv_toks = p1;
    // 5 AR decode steps -> ar_t1.pos reaches 11 (> sliding_window=8); final sampled cur_tok is NOT fed to KV!
    for (int s = 0; s < 5; ++s) {
      int one[1] = {cur_tok};
      ar_l = ForwardTokensGpu(dw, one, ar_t1, ws, false, stream,
                              ForwardLogitsMode::kLastRowOnly, nullptr, gcap, nullptr, force_exact);
      CommitDFlashContextGpu(*gpu_dfw, gcap.rows, 1, ar_t1.pos - 1, ar_df1, df_ws, stream, force_exact);
      ar_kv_toks.push_back(cur_tok);
      cur_tok = ArgMaxRow(ar_l.data(), g.vocab);
    }
    CHECK(ar_t1.pos == 11 && int(ar_kv_toks.size()) == 11 && ar_df1.end == 11);
    turn_cache.Capture(tenant, ar_kv_toks, ar_t1, &ar_df1, stream);
    HIP_OK(hipStreamSynchronize(stream));

    std::vector<int> ar_p2 = ar_kv_toks;
    ar_p2.push_back(cur_tok);
    ar_p2.push_back(41);
    ar_p2.push_back(43);
    MuseDeviceState ar_t2(g, 64, kv_fmt), ar_cold(g, 64, kv_fmt);
    MuseDFlashDeviceState ar_df2(dg), ar_cold_df(dg);
    const int r_ar = turn_cache.RestoreBestPrefix(tenant, ar_p2, ar_t2, &ar_df2, stream);
    HIP_OK(hipStreamSynchronize(stream));
    CHECK(r_ar == 11 && ar_t2.pos == 11 && ar_df2.end == 11);
    const std::vector<int> ar_suf = {cur_tok, 41, 43};
    const auto ar_t2_logits = ForwardTokensGpu(dw, ar_suf, ar_t2, ws, false, stream,
                                               ForwardLogitsMode::kLastRowOnly, nullptr, gcap, nullptr, force_exact);
    CommitDFlashContextGpu(*gpu_dfw, gcap.rows, int(ar_suf.size()), ar_t2.pos - int(ar_suf.size()),
                           ar_df2, df_ws, stream, force_exact);
    const auto ar_cold_logits = ForwardTokensGpu(dw, ar_p2, ar_cold, ws, false, stream,
                                                 ForwardLogitsMode::kLastRowOnly, nullptr, gcap, nullptr, force_exact);
    CommitDFlashContextGpu(*gpu_dfw, gcap.rows, int(ar_p2.size()), 0, ar_cold_df, df_ws, stream, force_exact);
    // Also verify bit-exact KV capture/restore parity against the same prefill+decode schedule (0.0000000 in ALL modes).
    const auto ar_same_logits = ForwardTokensGpu(dw, ar_suf, ar_t1, ws, false, stream,
                                                 ForwardLogitsMode::kLastRowOnly, nullptr, {}, nullptr, force_exact);
    const float diff_ar_same = MaxAbsDiff(ar_t2_logits, ar_same_logits);
    const float diff_ar_turn2 = MaxAbsDiff(ar_t2_logits, ar_cold_logits);
    std::printf("[%s] Check 12a AR post-decode turn-end restore(11 > swa=8) exact_kv=%.7f vs_cold_prefill=%.7f\n",
                tag, diff_ar_same, diff_ar_turn2);
    CHECK(diff_ar_same == 0.0f);
    if (force_exact) CHECK(diff_ar_turn2 == 0.0f);
    else CHECK(diff_ar_turn2 < 2.5e-2f);
    if (force_exact) {
      DFlashProposeOptions dopt{};
      dopt.max_tokens = dg.Proposals();
      const int t2_anc = ArgMaxRow(ar_t2_logits.data(), g.vocab);
      const auto p_cached = ProposeDFlashBlockGpu(*gpu_dfw, dw, &ws, ar_df2, df_ws, t2_anc, ar_t2.pos, dopt, stream, true);
      const auto p_cold = ProposeDFlashBlockGpu(*gpu_dfw, dw, &ws, ar_cold_df, df_ws, t2_anc, ar_cold.pos, dopt, stream, true);
      CHECK(p_cached == p_cold);
    }

    // 12b. Post-decode DFlash2 31-node Tree commit-on-done + turn-end capture & restore parity.
    const std::vector<int> tp1(prompt.begin(), prompt.begin() + 10);
    MuseDeviceState tr_t1(g, 64, kv_fmt);
    MuseDFlashDeviceState tr_df1(dg);
    const auto tr_pl = ForwardTokensGpu(dw, tp1, tr_t1, ws, false, stream,
                                        ForwardLogitsMode::kLastRowOnly, nullptr, gcap, nullptr, force_exact);
    CommitDFlashContextGpu(*gpu_dfw, gcap.rows, int(tp1.size()), 0, tr_df1, df_ws, stream, force_exact);
    const int tr_anc = ArgMaxRow(tr_pl.data(), g.vocab);
    std::vector<int> tr_cands;
    DFlashProposeOptions topt{};
    topt.max_tokens = dg.Proposals();
    topt.cand_ids = &tr_cands;
    const auto tr_drafts = ProposeDFlashBlockGpu(*gpu_dfw, dw, &ws, tr_df1, df_ws, tr_anc,
                                                 tr_t1.pos, topt, stream, force_exact);
    const auto tr_tree = crucible::dflash::Plan(tr_anc, tr_drafts, tr_cands, dg.selector_top_k);
    const auto tr_paths = crucible::dflash::Layout(tr_tree);
    MuseVerifyStaging tr_stage(g, crucible::dflash::kTreeRows, kv_fmt);
    const auto tr_logits = ForwardTokensGpu(dw, tr_tree.Inputs(), tr_t1, ws, false, stream,
                                            ForwardLogitsMode::kAllRows, &tr_stage, gcap, &tr_paths, force_exact);
    std::vector<int> tr_walk_toks;
    const int tr_last = crucible::dflash::Walk(
        tr_tree,
        [&](int row, int) { return ArgMaxRow(tr_logits.data() + size_t(row) * g.vocab, g.vocab); },
        [&](int tok, bool) {
          tr_walk_toks.push_back(tok);
          return int(tr_walk_toks.size()) >= 16;
        });
    const int tr_commit = int(tr_paths.depth[tr_last]) + 1;
    CompactTreeGpu(tr_t1, tr_stage, gcap, 0, tr_paths, tr_last, stream);
    CommitVerifyPrefixGpu(tr_t1, tr_stage, tr_commit, stream);
    CommitDFlashContextGpu(*gpu_dfw, gcap.rows, tr_commit, tr_t1.pos - tr_commit, tr_df1, df_ws, stream, force_exact);
    std::vector<int> tr_kv_toks = tp1;
    for (int j = 0; j < tr_commit; ++j) tr_kv_toks.push_back(tr_tree.tokens[size_t(tr_paths.key[tr_last][j])]);
    CHECK(int(tr_kv_toks.size()) == tr_t1.pos && tr_df1.end == tr_t1.pos);
    turn_cache.Capture(tenant, tr_kv_toks, tr_t1, &tr_df1, stream);
    HIP_OK(hipStreamSynchronize(stream));

    std::vector<int> tp2 = tr_kv_toks;
    tp2.push_back(tr_walk_toks.back());
    tp2.push_back(61);
    tp2.push_back(63);
    MuseDeviceState tr_t2(g, 64, kv_fmt), tr_cold(g, 64, kv_fmt);
    MuseDFlashDeviceState tr_df2(dg), tr_cold_df(dg);
    const int r_tr = turn_cache.RestoreBestPrefix(tenant, tp2, tr_t2, &tr_df2, stream);
    HIP_OK(hipStreamSynchronize(stream));
    CHECK(r_tr == int(tr_kv_toks.size()) && r_tr > int(tp1.size()) && tr_df2.end == r_tr);
    const std::vector<int> tr_suf = {tr_walk_toks.back(), 61, 63};
    const auto tr_t2_logits = ForwardTokensGpu(dw, tr_suf, tr_t2, ws, false, stream,
                                               ForwardLogitsMode::kLastRowOnly, nullptr, gcap, nullptr, force_exact);
    CommitDFlashContextGpu(*gpu_dfw, gcap.rows, int(tr_suf.size()), tr_t2.pos - int(tr_suf.size()),
                           tr_df2, df_ws, stream, force_exact);
    const auto tr_cold_logits = ForwardTokensGpu(dw, tp2, tr_cold, ws, false, stream,
                                                 ForwardLogitsMode::kLastRowOnly, nullptr, gcap, nullptr, force_exact);
    CommitDFlashContextGpu(*gpu_dfw, gcap.rows, int(tp2.size()), 0, tr_cold_df, df_ws, stream, force_exact);
    const float diff_tr_turn2 = MaxAbsDiff(tr_t2_logits, tr_cold_logits);
    std::printf("[%s] Check 12b DFlash2 tree post-decode turn-end restore(%d > 10) max_abs_diff = %.7f\n",
                tag, r_tr, diff_tr_turn2);
    if (force_exact) CHECK(diff_tr_turn2 == 0.0f);
    else CHECK(diff_tr_turn2 < 2.5e-2f);
    if (force_exact) {
      DFlashProposeOptions dopt{};
      dopt.max_tokens = dg.Proposals();
      const int t2_anc = ArgMaxRow(tr_t2_logits.data(), g.vocab);
      const auto p_cached = ProposeDFlashBlockGpu(*gpu_dfw, dw, &ws, tr_df2, df_ws, t2_anc, tr_t2.pos, dopt, stream, true);
      const auto p_cold = ProposeDFlashBlockGpu(*gpu_dfw, dw, &ws, tr_cold_df, df_ws, t2_anc, tr_cold.pos, dopt, stream, true);
      CHECK(p_cached == p_cold);
    }
  }

  HIP_OK(hipStreamDestroy(stream));
}

static void PluginLineSink(const char* line, size_t len, void* ud) {
  static_cast<std::vector<std::string>*>(ud)->emplace_back(line, len);
}

static bool ParseJsonIntField(const std::string& line, const std::string& key, int& out) {
  const size_t pos = line.find(key);
  if (pos == std::string::npos) return false;
  const char* p = line.c_str() + pos + key.size();
  char* end = nullptr;
  const long v = std::strtol(p, &end, 10);
  if (end == p) return false;
  out = int(v);
  return true;
}

static std::string FmtIntList(const std::vector<int>& ids) {
  std::string out = "[";
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(ids[i]);
  }
  out += "]";
  return out;
}

static int FindCachedTokensLine(const std::vector<std::string>& lines, size_t from) {
  for (size_t i = from; i < lines.size(); ++i) {
    if (lines[i].find("\"event\":\"opened\"") != std::string::npos) {
      int v = -1;
      if (ParseJsonIntField(lines[i], "\"cached_tokens\":", v)) return v;
    }
  }
  return -1;
}

static std::vector<int> CollectEventTokensFor(const std::vector<std::string>& lines, size_t from, int req_id) {
  const std::string req_pat = "\"request_id\":" + std::to_string(req_id) + ",";
  std::vector<int> toks;
  for (size_t i = from; i < lines.size(); ++i) {
    if (lines[i].find("\"event\":\"token\"") != std::string::npos &&
        lines[i].find(req_pat) != std::string::npos) {
      int id = -1;
      if (ParseJsonIntField(lines[i], "\"id\":", id)) toks.push_back(id);
    }
  }
  return toks;
}

static bool SawDoneFor(const std::vector<std::string>& lines, size_t from, int req_id) {
  const std::string req_pat = "\"request_id\":" + std::to_string(req_id) + ",";
  for (size_t i = from; i < lines.size(); ++i) {
    if (lines[i].find("\"event\":\"done\"") != std::string::npos &&
        lines[i].find(req_pat) != std::string::npos) {
      return true;
    }
  }
  return false;
}

// Rotation can end a lease before done. Token events carry cumulative progress,
// but the length-adjusted proposal budget applies only to the final totals.
static void CheckDraftTotals(const std::vector<std::string>& lines, size_t start, int id, int fixed, bool adaptive) {
  int steps = 0, proposed = 0, accepted = 0, verified = 0;
  for (size_t i = start; i < lines.size(); ++i) {
    const auto& line = lines[i];
    int request = 0;
    if (!ParseJsonIntField(line, "\"request_id\":", request) || request != id) continue;
    const bool done = line.find("\"event\":\"done\"") != std::string::npos;
    const bool token = line.find("\"event\":\"token\"") != std::string::npos;
    if (!done && !token) continue;
    int n = 0, p = 0, a = 0;
    if (!ParseJsonIntField(line, "\"spec_steps\":", n)) {
      CHECK(!done && !steps);
      continue;
    }
    CHECK(ParseJsonIntField(line, "\"draft_proposed\":", p));
    CHECK(ParseJsonIntField(line, "\"draft_accepted\":", a));
    CHECK(n > 0 && n >= steps && p >= proposed && p <= fixed && a >= accepted && a <= p);
    if (done) {
      CHECK(steps > 0 && n == steps && p == proposed && a == accepted);
      // One cold 3-wide probe saves at most four proposals. Require a replay after graph capture.
      CHECK(adaptive ? fixed - p >= 8 : p == fixed);
      ++verified;
    }
    steps = n;
    proposed = p;
    accepted = a;
  }
  CHECK(verified == 1);
}

static void RunPluginTurnEndMode(const crucible_plugin_v1_t& vt, const std::string& tdir,
                                 const std::string& ddir, bool use_dflash, bool use_tree, bool exact,
                                 bool adaptive = false) {
  setenv("CRUCIBLE_EXACT", exact ? "1" : "0", 1);
  const char* mode_tag = adaptive ? "ADAPTIVE" : use_dflash ? (use_tree ? "TREE" : "LINEAR") : "AR";
  std::vector<std::string> lines;
  std::vector<const char*> args = {"--streams", use_dflash && !use_tree ? "4" : "2", "--ctx", "64",
                                   "--cache-mib", "64", "--prefill", "4"};
  if (use_dflash) {
    args.push_back("--dflash");
    args.push_back(ddir.c_str());
    if (use_tree) args.push_back("--dflash-tree");
    if (adaptive) args.push_back("--dflash-adaptive");
  }
  crucible_serve_cfg_t cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.checkpoint = tdir.c_str();
  cfg.args = args.data();
  cfg.n_args = args.size();
  crucible_serve_t* srv = nullptr;
  int32_t exit_code = -1;
  CHECK(vt.serve_start(&cfg, PluginLineSink, &lines, &srv, &exit_code) == CRUCIBLE_OK);
  if (!srv) return;

  auto send = [&](const std::string& cmd) {
    CHECK(vt.serve_command(srv, cmd.c_str(), cmd.size()) == CRUCIBLE_OK);
  };
  auto prefill_all = [&](int id, size_t plen) {
    for (int it = 0; it < 32; ++it) {
      const size_t b = lines.size();
      send(R"({"op":"prefill","request_id":)" + std::to_string(id) + "}");
      int cur = -1;
      for (size_t i = b; i < lines.size(); ++i) {
        if (lines[i].find("\"event\":\"batch_end\"") != std::string::npos) {
          ParseJsonIntField(lines[i], "\"cursor\":", cur);
        }
      }
      if (cur >= int(plen)) return;
    }
    CHECK(false);
  };
  auto decode_until_done = [&](int id, bool spec_op) {
    for (int it = 0; it < 32; ++it) {
      if (SawDoneFor(lines, 0, id)) return;
      if (spec_op) send(R"({"op":"spec_step","request_id":)" + std::to_string(id) + "}");
      else send(R"({"op":"step","request_ids":[)" + std::to_string(id) + "]}");
    }
    CHECK(SawDoneFor(lines, 0, id));
  };

  const int spec_v = use_dflash ? 4 : 0;
  // 1. Single-slot Turn 1 -> Turn 2 crossing SWA wrap-around (len 6 + 4 KV-valid reply tokens = 10 > swa=8).
  const std::vector<int> p1 = {1, 5, 9, 13, 17, 21};
  const size_t t1_s = lines.size();
  send(R"({"op":"open","request_id":1,"request":{"ids":)" + FmtIntList(p1) +
       R"(,"max_tokens":5,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0,"stop_ids":[]}})");
  CHECK(FindCachedTokensLine(lines, t1_s) == 0);
  prefill_all(1, p1.size());
  decode_until_done(1, use_dflash);
  const auto r1 = CollectEventTokensFor(lines, t1_s, 1);
  CHECK(r1.size() == 5);

  std::vector<int> p2 = p1;
  p2.insert(p2.end(), r1.begin(), r1.end());
  p2.push_back(41);
  p2.push_back(43);
  const size_t t2_s = lines.size();
  send(R"({"op":"open","request_id":2,"request":{"ids":)" + FmtIntList(p2) +
       R"(,"max_tokens":3,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0,"stop_ids":[]}})");
  const int hit_t2 = FindCachedTokensLine(lines, t2_s);
  CHECK(hit_t2 == 10);
  prefill_all(2, p2.size());
  decode_until_done(2, use_dflash);
  const auto t2_cached = CollectEventTokensFor(lines, t2_s, 2);

  const size_t t2c_s = lines.size();
  send(R"({"op":"open","request_id":3,"request":{"ids":)" + FmtIntList(p2) +
       R"(,"max_tokens":3,"spec":)" + std::to_string(spec_v) +
       R"(,"temperature":0,"stop_ids":[],"cache_control":"bypass"}})");
  CHECK(FindCachedTokensLine(lines, t2c_s) == 0);
  prefill_all(3, p2.size());
  decode_until_done(3, use_dflash);
  const auto t2_cold = CollectEventTokensFor(lines, t2c_s, 3);
  CHECK(t2_cached.size() == 3 && t2_cold.size() == 3);
  if (exact) {
    CHECK(t2_cached == t2_cold);
  } else {
    // Fast dense BF16-WMMA prefill vs FP32-GEMV decode can flip near-tied random-weight argmax (~0.0117 logit diff);
    // verify repeated cache restore of the same turn-end snapshot is 100% deterministic.
    const size_t t2r_s = lines.size();
    send(R"({"op":"open","request_id":4,"request":{"ids":)" + FmtIntList(p2) +
         R"(,"max_tokens":3,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0,"stop_ids":[]}})");
    CHECK(FindCachedTokensLine(lines, t2r_s) == 10);
    prefill_all(4, p2.size());
    decode_until_done(4, use_dflash);
    const auto t2_repeat = CollectEventTokensFor(lines, t2r_s, 4);
    CHECK(t2_cached == t2_repeat);
  }

  // 2. Stop-token termination: pick first non-repeating token at idx >= 2 so stop_ids triggers predictably,
  //    and verify unsent stop token is NEVER cached.
  const std::vector<int> sp1 = {2, 6, 10, 14, 18, 22};
  const size_t sp_probe = lines.size();
  send(R"({"op":"open","request_id":10,"request":{"ids":)" + FmtIntList(sp1) +
       R"(,"max_tokens":6,"spec":)" + std::to_string(spec_v) +
       R"(,"temperature":0,"stop_ids":[],"cache_control":"bypass"}})");
  prefill_all(10, sp1.size());
  decode_until_done(10, use_dflash);
  const auto sp_toks = CollectEventTokensFor(lines, sp_probe, 10);
  CHECK(sp_toks.size() == 6);
  int sp_stop_tok = sp_toks[3];
  size_t sp_stop_count = 4;
  for (size_t idx = 2; idx < sp_toks.size(); ++idx) {
    bool dup = false;
    for (size_t j = 0; j < idx; ++j) if (sp_toks[j] == sp_toks[idx]) dup = true;
    if (!dup) {
      sp_stop_tok = sp_toks[idx];
      sp_stop_count = idx + 1;
      break;
    }
  }

  const size_t sp_run = lines.size();
  send(R"({"op":"open","request_id":11,"request":{"ids":)" + FmtIntList(sp1) +
       R"(,"max_tokens":10,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0,"stop_ids":[)" +
       std::to_string(sp_stop_tok) + "]}}");
  prefill_all(11, sp1.size());
  decode_until_done(11, use_dflash);
  const auto sp_emitted = CollectEventTokensFor(lines, sp_run, 11);
  CHECK(sp_emitted.size() == sp_stop_count && sp_emitted.back() == sp_stop_tok);

  std::vector<int> sp2 = sp1;
  sp2.insert(sp2.end(), sp_emitted.begin(), sp_emitted.end());
  sp2.push_back(71);
  const size_t sp2_s = lines.size();
  send(R"({"op":"open","request_id":12,"request":{"ids":)" + FmtIntList(sp2) +
       R"(,"max_tokens":2,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0,"stop_ids":[]}})");
  CHECK(FindCachedTokensLine(lines, sp2_s) == int(sp1.size() + sp_emitted.size() - 1));
  prefill_all(12, sp2.size());
  decode_until_done(12, use_dflash);
  const auto sp2_cached = CollectEventTokensFor(lines, sp2_s, 12);

  const size_t sp2c_s = lines.size();
  send(R"({"op":"open","request_id":13,"request":{"ids":)" + FmtIntList(sp2) +
       R"(,"max_tokens":2,"spec":)" + std::to_string(spec_v) +
       R"(,"temperature":0,"stop_ids":[],"cache_control":"bypass"}})");
  prefill_all(13, sp2.size());
  decode_until_done(13, use_dflash);
  const auto sp2_cold = CollectEventTokensFor(lines, sp2c_s, 13);
  CHECK(sp2_cached.size() == 2 && sp2_cold.size() == 2);
  if (exact) CHECK(sp2_cached == sp2_cold);

  // 3. Batched C=2 decode (step + verify_step) with both slots finishing -> both turn-end snapshots captured!
  const std::vector<int> bp_a = {3, 8, 13, 18, 23};
  const std::vector<int> bp_b = {4, 9, 14, 19, 24};
  const size_t ba_s = lines.size();
  send(R"({"op":"open","request_id":20,"request":{"ids":)" + FmtIntList(bp_a) +
       R"(,"max_tokens":4,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0,"stop_ids":[]}})");
  send(R"({"op":"open","request_id":21,"request":{"ids":)" + FmtIntList(bp_b) +
       R"(,"max_tokens":4,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0,"stop_ids":[]}})");
  prefill_all(20, bp_a.size());
  prefill_all(21, bp_b.size());
  for (int it = 0; it < 16; ++it) {
    const bool da = SawDoneFor(lines, ba_s, 20), db = SawDoneFor(lines, ba_s, 21);
    if (da && db) break;
    std::string id_list = (!da && !db) ? "[20,21]" : (!da ? "[20]" : "[21]");
    if (it == 0) send(R"({"op":"step","request_ids":)" + id_list + "}");
    else if (use_dflash) send(R"({"op":"verify_step","request_ids":)" + id_list + "}");
    else send(R"({"op":"step","request_ids":)" + id_list + "}");
  }
  const auto br_a = CollectEventTokensFor(lines, ba_s, 20);
  const auto br_b = CollectEventTokensFor(lines, ba_s, 21);
  CHECK(br_a.size() == 4 && br_b.size() == 4);

  for (int idx = 0; idx < 2; ++idx) {
    std::vector<int> bp2 = (idx == 0) ? bp_a : bp_b;
    const auto& br = (idx == 0) ? br_a : br_b;
    bp2.insert(bp2.end(), br.begin(), br.end());
    bp2.push_back(91);
    const int rid = 22 + idx * 2;
    const size_t s0 = lines.size();
    send(R"({"op":"open","request_id":)" + std::to_string(rid) + R"(,"request":{"ids":)" + FmtIntList(bp2) +
         R"(,"max_tokens":2,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0,"stop_ids":[]}})");
    CHECK(FindCachedTokensLine(lines, s0) == 8);
    prefill_all(rid, bp2.size());
    decode_until_done(rid, use_dflash);
    const auto got_c = CollectEventTokensFor(lines, s0, rid);

    const size_t sc = lines.size();
    send(R"({"op":"open","request_id":)" + std::to_string(rid + 1) + R"(,"request":{"ids":)" + FmtIntList(bp2) +
         R"(,"max_tokens":2,"spec":)" + std::to_string(spec_v) +
         R"(,"temperature":0,"stop_ids":[],"cache_control":"bypass"}})");
    prefill_all(rid + 1, bp2.size());
    decode_until_done(rid + 1, use_dflash);
    const auto got_cold = CollectEventTokensFor(lines, sc, rid + 1);
    CHECK(got_c.size() == 2 && got_cold.size() == 2);
    if (exact) CHECK(got_c == got_cold);
  }

  // 3b. Batched C=2 AR step where BOTH slots finish directly inside Step() (exercises ScatterPendingTaps +
  //     FlushPendingDraft before turn-end capture when DFlash2 is active!).
  const std::vector<int> ba2_a = {5, 11, 17, 23, 29};
  const std::vector<int> ba2_b = {6, 12, 18, 24, 30};
  const size_t ba2_s = lines.size();
  send(R"({"op":"open","request_id":26,"request":{"ids":)" + FmtIntList(ba2_a) +
       R"(,"max_tokens":2,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0,"stop_ids":[]}})");
  send(R"({"op":"open","request_id":27,"request":{"ids":)" + FmtIntList(ba2_b) +
       R"(,"max_tokens":2,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0,"stop_ids":[]}})");
  prefill_all(26, ba2_a.size());
  prefill_all(27, ba2_b.size());
  send(R"({"op":"step","request_ids":[26,27]})");
  const auto ba2_ra = CollectEventTokensFor(lines, ba2_s, 26);
  const auto ba2_rb = CollectEventTokensFor(lines, ba2_s, 27);
  CHECK(ba2_ra.size() == 2 && ba2_rb.size() == 2);
  std::vector<int> ba2_p2 = ba2_a;
  ba2_p2.insert(ba2_p2.end(), ba2_ra.begin(), ba2_ra.end());
  ba2_p2.push_back(93);
  const size_t ba2_chk = lines.size();
  send(R"({"op":"open","request_id":28,"request":{"ids":)" + FmtIntList(ba2_p2) +
       R"(,"max_tokens":1,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0,"stop_ids":[]}})");
  CHECK(FindCachedTokensLine(lines, ba2_chk) == 6);
  send(R"({"op":"close","request_id":28})");

  // 4. Mid-decode explicit close captures KV-valid tokens; partial-prefill close, bypass, and tenant isolation do NOT.
  const std::vector<int> mp = {7, 11, 15, 19, 23};
  const size_t m_s = lines.size();
  send(R"({"op":"open","request_id":30,"request":{"ids":)" + FmtIntList(mp) +
       R"(,"max_tokens":10,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0}})");
  prefill_all(30, mp.size());
  send(R"({"op":"step","request_ids":[30]})");
  send(R"({"op":"close","request_id":30})");
  const auto mr = CollectEventTokensFor(lines, m_s, 30);
  CHECK(mr.size() == 2);
  std::vector<int> mp2 = mp;
  mp2.insert(mp2.end(), mr.begin(), mr.end());
  mp2.push_back(99);
  const size_t m2_s = lines.size();
  send(R"({"op":"open","request_id":31,"request":{"ids":)" + FmtIntList(mp2) +
       R"(,"max_tokens":1,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0}})");
  CHECK(FindCachedTokensLine(lines, m2_s) == 6);
  send(R"({"op":"close","request_id":31})");

  // Partial prefill close (no capture).
  send(R"({"op":"open","request_id":32,"request":{"ids":[8,12,16,20,24,28],"max_tokens":2,"spec":)" +
       std::to_string(spec_v) + R"(,"temperature":0}})");
  send(R"({"op":"prefill","request_id":32})");  // only 4 of 6 tokens prefilled
  send(R"({"op":"close","request_id":32})");
  const size_t p33_s = lines.size();
  send(R"({"op":"open","request_id":33,"request":{"ids":[8,12,16,20,24,28,32],"max_tokens":1,"spec":)" +
       std::to_string(spec_v) + R"(,"temperature":0}})");
  CHECK(FindCachedTokensLine(lines, p33_s) == 0);
  send(R"({"op":"close","request_id":33})");

  // Bypass turn-end (no capture) & tenant isolation.
  const std::vector<int> byp = {15, 25, 35, 45, 55};
  const size_t b_s = lines.size();
  send(R"({"op":"open","request_id":34,"request":{"ids":)" + FmtIntList(byp) +
       R"(,"max_tokens":3,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0,"cache_control":"bypass"}})");
  prefill_all(34, byp.size());
  decode_until_done(34, use_dflash);
  const auto br_byp = CollectEventTokensFor(lines, b_s, 34);
  std::vector<int> byp2 = byp;
  byp2.insert(byp2.end(), br_byp.begin(), br_byp.end());
  byp2.push_back(65);
  const size_t b2_s = lines.size();
  send(R"({"op":"open","request_id":35,"request":{"ids":)" + FmtIntList(byp2) +
       R"(,"max_tokens":1,"spec":)" + std::to_string(spec_v) + R"(,"temperature":0}})");
  CHECK(FindCachedTokensLine(lines, b2_s) == 0);
  send(R"({"op":"close","request_id":35})");

  const size_t iso_s = lines.size();
  send(R"({"op":"open","request_id":36,"request":{"ids":)" + FmtIntList(p2) +
       R"(,"max_tokens":1,"spec":)" + std::to_string(spec_v) +
       R"(,"temperature":0,"tenant":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"}})");
  CHECK(FindCachedTokensLine(lines, iso_s) == 0);
  send(R"({"op":"close","request_id":36})");

  // Identical histories and keyed draws must agree within a batch, even when fast and exact logits differ.
  if (use_dflash && !use_tree) {
    for (const std::vector<int>& ids : {std::vector<int>{39}, {40, 41}, {42, 43, 44, 45}}) {
      const size_t start = lines.size();
      for (int id : ids) {
        send(R"({"op":"open","request_id":)" + std::to_string(id) + R"(,"request":{"ids":)" + FmtIntList(p1) +
             R"(,"max_tokens":20,"spec":7,"temperature":0.8,"top_k":16,"top_p":0.95,"seed":42,)"
             R"("stop_ids":[],"cache_control":"bypass"}})");
        prefill_all(id, p1.size());
      }
      // Account for the length tail separately so it cannot masquerade as narrowing.
      int fixed = 0;
      for (int it = 0; it < 20 && !SawDoneFor(lines, start, ids.front()); ++it) {
        const int generated = int(CollectEventTokensFor(lines, start, ids.front()).size());
        fixed += std::min(7, 20 - generated - 1);
        const size_t before = lines.size();
        send(R"({"op":"verify_step","request_ids":)" + FmtIntList(ids) + "}");
        const auto tokens = CollectEventTokensFor(lines, before, ids.front());
        for (int id : ids) {
          CHECK(CollectEventTokensFor(lines, before, id) == tokens);
          CHECK(SawDoneFor(lines, before, id) == SawDoneFor(lines, before, ids.front()));
        }
      }
      CHECK(SawDoneFor(lines, start, ids.front()));
      CHECK(CollectEventTokensFor(lines, start, ids.front()).size() == 20);
      for (int id : ids) CheckDraftTotals(lines, start, id, fixed, adaptive && !exact);
    }
  }

  send(R"({"op":"shutdown"})");
  CHECK(vt.serve_stop(srv, &exit_code) == CRUCIBLE_OK);
  CHECK(exit_code == 0);
  std::printf("[PLUGIN-%s-%s] Check 13 GPU plugin turn-end KV cache (AR/Spec/Batch/Stop/Close/Bypass/Tenant) OK\n",
              mode_tag, exact ? "EXACT" : "FAST");
}

#include "vision_gpu_cases.h"

static void RunPluginTurnEndSuite(const fs::path& base, const std::string& plugin_path) {
  void* handle = dlopen(plugin_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    std::fprintf(stderr, "FAIL dlopen(%s): %s\n", plugin_path.c_str(), dlerror());
    ++g_failures;
    return;
  }
  auto entry = reinterpret_cast<crucible_plugin_v1_fn>(dlsym(handle, CRUCIBLE_PLUGIN_ENTRY_SYMBOL));
  CHECK(entry != nullptr);
  if (entry) {
    crucible_plugin_v1_t vt{};
    vt.struct_size = sizeof(vt);
    CHECK(entry(&vt) == CRUCIBLE_OK);
    const fs::path tdir = base / "plugin_target_dense";
    const fs::path ddir = base / "plugin_draft_dense";
    WriteTinyTarget(tdir, false);
    WriteTinyDFlash(ddir, false);
    for (bool exact : {true, false}) {
      RunPluginTurnEndMode(vt, tdir.string(), ddir.string(), false, false, exact);
      RunPluginTurnEndMode(vt, tdir.string(), ddir.string(), true, false, exact);
      RunPluginTurnEndMode(vt, tdir.string(), ddir.string(), true, false, exact, /*adaptive=*/true);
      RunPluginTurnEndMode(vt, tdir.string(), ddir.string(), true, true, exact);
    }
    WriteTinyTarget(tdir, false, true);
    for (bool exact : {false, true}) RunImageServe(vt, tdir.string(), ddir.string(), exact);
    unsetenv("CRUCIBLE_EXACT");
  }
  dlclose(handle);
}

// Issue #431: session start allocates the FP16 tile, so the first wide prefill of a warm process does not.
// 0-ULP parity of GQA-16 grouped decode attention (Decode1, SplitKv, SlotsExact) vs baseline 1-head-per-block kernels.
template <typename Kv>
static void TestDecodeGqa16Parity(hipStream_t stream) {
  constexpr int kQHeads = 32;
  constexpr int kKvHeads = 2;
  constexpr int kHeadDim = 128;
  constexpr int kMaxLen = 1024;
  constexpr int kMaxSplits = 16;
  constexpr float kScale = 0.0883883476f;  // 1 / sqrt(128)

  uint32_t s = 0x51a7c321u;
  auto nextf = [&](float amp) {
    s = s * 1664525u + 1013904223u;
    return (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * amp;
  };

  std::vector<float> hq(kQHeads * kHeadDim);
  std::vector<float> hgate(kQHeads * kHeadDim);
  std::vector<Kv> hk(size_t(kMaxLen) * kKvHeads * kHeadDim);
  std::vector<Kv> hv(size_t(kMaxLen) * kKvHeads * kHeadDim);
  for (float& v : hq) v = nextf(0.4f);
  for (float& v : hgate) v = nextf(0.6f);
  for (size_t i = 0; i < hk.size(); ++i) {
    const float kf = nextf(0.35f), vf = nextf(0.35f);
    if constexpr (std::is_same_v<Kv, uint16_t>) {
      hk[i] = crucible::exl3_host::F32ToBf16Bits(kf);
      hv[i] = crucible::exl3_host::F32ToBf16Bits(vf);
    } else {
      hk[i] = kf;
      hv[i] = vf;
    }
  }

  float *dq = nullptr, *dgate = nullptr, *dout_ref = nullptr, *dout_new = nullptr;
  float *dm_ref = nullptr, *dl_ref = nullptr, *do_ref = nullptr;
  float *dm_new = nullptr, *dl_new = nullptr, *do_new = nullptr;
  Kv *dk = nullptr, *dv = nullptr;
  int* dpos = nullptr;
  HIP_OK(hipMalloc(&dq, hq.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dgate, hgate.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dout_ref, hq.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dout_new, hq.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dm_ref, size_t(kQHeads) * kMaxSplits * sizeof(float)));
  HIP_OK(hipMalloc(&dl_ref, size_t(kQHeads) * kMaxSplits * sizeof(float)));
  HIP_OK(hipMalloc(&do_ref, size_t(kQHeads) * kMaxSplits * kHeadDim * sizeof(float)));
  HIP_OK(hipMalloc(&dm_new, size_t(kQHeads) * kMaxSplits * sizeof(float)));
  HIP_OK(hipMalloc(&dl_new, size_t(kQHeads) * kMaxSplits * sizeof(float)));
  HIP_OK(hipMalloc(&do_new, size_t(kQHeads) * kMaxSplits * kHeadDim * sizeof(float)));
  HIP_OK(hipMalloc(&dk, hk.size() * sizeof(Kv)));
  HIP_OK(hipMalloc(&dv, hv.size() * sizeof(Kv)));
  HIP_OK(hipMalloc(&dpos, sizeof(int)));
  HIP_OK(hipMemcpyAsync(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(dgate, hgate.data(), hgate.size() * sizeof(float), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(dk, hk.data(), hk.size() * sizeof(Kv), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(dv, hv.data(), hv.size() * sizeof(Kv), hipMemcpyHostToDevice, stream));

  MuseKvView<Kv> kv{};
  kv.k = dk;
  kv.v = dv;
  MuseKvView<Kv> empty_stage{};
  // The one-head kernels read the flat cache. For full layers the shared kernels read a paged copy.
  DeviceArena pages(16u << 20);
  GuardedPageTables tables;
  const MuseKvView<Kv> paged = PagedCopy(pages, tables, kv, kMaxLen, kKvHeads * kHeadDim);

  std::vector<float> href(hq.size()), hnew(hq.size());

  // 1. MuseAttnDecode1Gqa16Kernel<Kv, false/true> vs MuseAttnDecode1Kernel (fast) and MuseAttnExactKernel (exact).
  for (int seq_len : {1, 15, 31, 32, 33, 127, 256, 321, 1024}) {
    const int pos = seq_len - 1;
    HIP_OK(hipMemcpyAsync(dpos, &pos, sizeof(int), hipMemcpyHostToDevice, stream));
    for (bool is_full : {true, false}) {
      const int swa_cap = 256;
      const int swa_win = 128;
      for (bool use_pos_dev : {false, true}) {
        const int* pdev = use_pos_dev ? dpos : nullptr;
        hipLaunchKernelGGL((MuseAttnDecode1Kernel<Kv>), dim3(kQHeads), dim3(32), 0, stream,
                           dq, dgate, kv, kQHeads, kKvHeads, kScale, pos, swa_cap, swa_win, is_full, true,
                           dout_ref, pdev);
        hipLaunchKernelGGL((MuseAttnDecode1Gqa16Kernel<Kv, false>), dim3(kQHeads / 16), dim3(512), 0, stream,
                           dq, dgate, is_full ? paged : kv, kQHeads, kKvHeads, kScale, pos, swa_cap, swa_win, is_full, true,
                           dout_new, pdev);
        HIP_OK(hipMemcpyAsync(href.data(), dout_ref, href.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipMemcpyAsync(hnew.data(), dout_new, hnew.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipStreamSynchronize(stream));
        CHECK(std::memcmp(href.data(), hnew.data(), href.size() * sizeof(float)) == 0);

        hipLaunchKernelGGL((MuseAttnExactKernel<Kv>), dim3(kQHeads, 1), dim3(32), 0, stream,
                           dq, dgate, kv, empty_stage, static_cast<const float*>(nullptr),
                           static_cast<const float*>(nullptr), kQHeads, kKvHeads, kHeadDim, kScale, pos,
                           swa_cap, swa_win, is_full, true, dout_ref,
                           static_cast<const crucible::dflash::TreePaths*>(nullptr), pdev);
        hipLaunchKernelGGL((MuseAttnDecode1Gqa16Kernel<Kv, true>), dim3(kQHeads / 16), dim3(512), 0, stream,
                           dq, dgate, is_full ? paged : kv, kQHeads, kKvHeads, kScale, pos, swa_cap, swa_win, is_full, true,
                           dout_new, pdev);
        HIP_OK(hipMemcpyAsync(href.data(), dout_ref, href.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipMemcpyAsync(hnew.data(), dout_new, hnew.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipStreamSynchronize(stream));
        CHECK(std::memcmp(href.data(), hnew.data(), href.size() * sizeof(float)) == 0);
      }
    }
  }

  // 2. MuseAttnSplitKvGqa16Kernel<Kv> vs MuseAttnSplitKvKernel<Kv> (combined via MuseAttnSplitKvReduceKernel).
  // With fewer keys than splits, some splits are empty. The first empty split starts at key 0.
  for (int seq_len : {1, 4, 64, 321, 513, 1024}) {
    const int pos = seq_len - 1;
    HIP_OK(hipMemcpyAsync(dpos, &pos, sizeof(int), hipMemcpyHostToDevice, stream));
    for (int n_splits : {2, 8, 16}) {
      for (bool is_full : {true, false}) {
        const int swa_cap = 256, swa_win = 128;
        const int k_min = is_full ? 0 : std::max(0, pos - swa_win + 1);
        hipLaunchKernelGGL((MuseAttnSplitKvKernel<Kv>), dim3(kQHeads, n_splits), dim3(32), 0, stream,
                           dq, kv, kQHeads, kKvHeads, kHeadDim, kScale, k_min, seq_len, swa_cap, is_full, n_splits,
                           do_ref, dm_ref, dl_ref, dpos, swa_win);
        hipLaunchKernelGGL(MuseAttnSplitKvReduceKernel, dim3(kQHeads), dim3(32), 0, stream,
                           do_ref, dm_ref, dl_ref, dgate, kHeadDim, n_splits, true, dout_ref);

        hipLaunchKernelGGL((MuseAttnSplitKvGqa16Kernel<Kv>), dim3(kQHeads / 16, n_splits), dim3(512), 0, stream,
                           dq, is_full ? paged : kv, kQHeads, kKvHeads, kScale, k_min, seq_len, swa_cap, is_full, n_splits,
                           do_new, dm_new, dl_new, dpos, swa_win);
        hipLaunchKernelGGL(MuseAttnSplitKvReduceKernel, dim3(kQHeads), dim3(32), 0, stream,
                           do_new, dm_new, dl_new, dgate, kHeadDim, n_splits, true, dout_new);

        HIP_OK(hipMemcpyAsync(href.data(), dout_ref, href.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipMemcpyAsync(hnew.data(), dout_new, hnew.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipStreamSynchronize(stream));
        CHECK(std::memcmp(href.data(), hnew.data(), href.size() * sizeof(float)) == 0);
      }
    }
  }

  // 3. MuseAttnSlotsExactGqa16Kernel<Kv> vs MuseAttnSlotsExactKernel<Kv> across 4 heterogeneous slots.
  constexpr int kSlots = 4;
  float *dq4 = nullptr, *dg4 = nullptr, *do4_ref = nullptr, *do4_new = nullptr;
  HIP_OK(hipMalloc(&dq4, size_t(kSlots) * hq.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dg4, size_t(kSlots) * hgate.size() * sizeof(float)));
  HIP_OK(hipMalloc(&do4_ref, size_t(kSlots) * hq.size() * sizeof(float)));
  HIP_OK(hipMalloc(&do4_new, size_t(kSlots) * hq.size() * sizeof(float)));
  for (int b = 0; b < kSlots; ++b) {
    HIP_OK(hipMemcpyAsync(dq4 + size_t(b) * hq.size(), hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(dg4 + size_t(b) * hgate.size(), hgate.data(), hgate.size() * sizeof(float), hipMemcpyHostToDevice, stream));
  }
  SlotKvViews8<Kv> kvs{}, paged_kvs{}, stages{};
  SlotMeta8 meta{};
  const int lens[kSlots] = {1, 33, 321, 512};
  for (int b = 0; b < kSlots; ++b) {
    kvs.slot[b] = kv;
    paged_kvs.slot[b] = paged;
    meta.pos[b] = lens[b] - 1;
    meta.swa_cap[b] = 256;
  }
  for (bool is_full : {true, false}) {
    hipLaunchKernelGGL((MuseAttnSlotsExactKernel<Kv>), dim3(kQHeads, kSlots), dim3(32), 0, stream,
                       dq4, dg4, kvs, stages, meta, 1, kQHeads, kKvHeads, kHeadDim, kScale, 128, is_full, true,
                       do4_ref, static_cast<const crucible::dflash::TreePaths*>(nullptr),
                       static_cast<const SlotMeta8*>(nullptr));
    hipLaunchKernelGGL((MuseAttnSlotsExactGqa16Kernel<Kv>), dim3(kQHeads / 16, kSlots), dim3(512), 0, stream,
                       dq4, dg4, is_full ? paged_kvs : kvs, meta, kQHeads, kKvHeads, kScale, 128, is_full, true, do4_new,
                       static_cast<const SlotMeta8*>(nullptr));
    std::vector<float> href4(size_t(kSlots) * hq.size()), hnew4(size_t(kSlots) * hq.size());
    HIP_OK(hipMemcpyAsync(href4.data(), do4_ref, href4.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyAsync(hnew4.data(), do4_new, hnew4.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    CHECK(std::memcmp(href4.data(), hnew4.data(), href4.size() * sizeof(float)) == 0);
  }

  HIP_OK(hipFree(dq4));
  HIP_OK(hipFree(dg4));
  HIP_OK(hipFree(do4_ref));
  HIP_OK(hipFree(do4_new));
  HIP_OK(hipFree(dq));
  HIP_OK(hipFree(dgate));
  HIP_OK(hipFree(dout_ref));
  HIP_OK(hipFree(dout_new));
  HIP_OK(hipFree(dm_ref));
  HIP_OK(hipFree(dl_ref));
  HIP_OK(hipFree(do_ref));
  HIP_OK(hipFree(dm_new));
  HIP_OK(hipFree(dl_new));
  HIP_OK(hipFree(do_new));
  HIP_OK(hipFree(dk));
  HIP_OK(hipFree(dv));
  HIP_OK(hipFree(dpos));
  std::printf("[MUSE-GQA16-%s] Decode1 + SplitKv + SlotsExact 0-ULP parity OK\n",
              std::is_same_v<Kv, uint16_t> ? "BF16" : "FP32");
}

static void TestStartupFp16Tile() {
  const auto& g = kMuseGlimmerTiny;
  const uint32_t tile_words = 0;
  MuseDeviceWeights dw;
  dw.layers.resize(1);
  MuseLinearRef& gate = dw.layers[0].mlp_gate;
  gate = {.in_dim = g.hidden, .out_dim = g.intermediate, .k = 4, .front_s = 1, .tiles = &tile_words};
  MuseDeviceWorkspace narrow(g, 128, 1, 256), exact(g, 256, 1, 256), wide(g, 256, 1, 256);
  ReserveFp16Tile(narrow, dw, false);
  ReserveFp16Tile(exact, dw, true);
  ReserveFp16Tile(wide, dw, false);
  CHECK(narrow.exl3_fp16_arena.base == nullptr);
  CHECK(exact.exl3_fp16_arena.base == nullptr);
  const void* at_start = wide.exl3_fp16_arena.base;
  const size_t capacity = wide.exl3_fp16_arena.capacity;
  CHECK(at_start != nullptr);
  for (int rows : {192, 256}) {
    CHECK(MaybeEnsureFp16TileSingle(wide, gate, rows, false, nullptr) == at_start);
    CHECK(wide.exl3_fp16_arena.capacity == capacity);
  }
}

int main(int argc, char** argv) {
  // The plugin cannot initialize the memory policy after HIP starts worker threads.
  CHECK(crucible::SetRuntimeMemoryDefaults());
  TestStartupFp16Tile();
  const fs::path tmp = fs::temp_directory_path() / ("muse_glimmer_gpu_parity_" + std::to_string(getpid()));
  RunSuite(tmp, /*exl3_target=*/false, /*exl3_draft=*/false, /*force_exact=*/true);
  RunSuite(tmp, /*exl3_target=*/false, /*exl3_draft=*/false, /*force_exact=*/false);
  RunSuite(tmp, /*exl3_target=*/true, /*exl3_draft=*/true, /*force_exact=*/true);
  RunSuite(tmp, /*exl3_target=*/true, /*exl3_draft=*/true, /*force_exact=*/false);

  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreate(&stream));
  TestVisionPatchLinear(stream);
  TestVisionHeads(stream);
  TestVisionWideHeads(stream);
  TestVisionScoreOffset(stream);
  TestVisionMaxGrid(stream);
  TestVisionGpu(tmp, false, stream);
  TestVisionGpu(tmp, true, stream);
  TestVerifyFront(stream);
  TestLaneMoves(stream);
  TestDFlashSharedAttention(stream);
  for (const int window : {9, 71}) TestSpecGqa4<uint16_t>(stream, window);
  for (const int window : {9, 71}) TestSpecGqa4<float>(stream, window);
  TestDecodeGqa16Parity<uint16_t>(stream);
  TestDecodeGqa16Parity<float>(stream);
  // 0-ULP parity of VisionResidualNormKernel (including delta == y aliasing and d=1536 / d=2048).
  for (int d : {1536, 2048}) {
    const int n = 32;
    uint32_t s = 0x77123456u ^ uint32_t(d);
    auto rf = [&](float a) {
      s = s * 1664525u + 1013904223u;
      return (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * a;
    };
    std::vector<float> h_delta(size_t(n) * d), h_db(d), h_res(size_t(n) * d), h_g(d), h_nb(d);
    for (float& v : h_delta) v = rf(0.8f);
    for (float& v : h_db) v = rf(0.2f);
    for (float& v : h_res) v = rf(1.0f);
    for (float& v : h_g) v = 1.0f + rf(0.3f);
    for (float& v : h_nb) v = rf(0.1f);
    float *dd = nullptr, *ddb = nullptr, *dr_ref = nullptr, *dr_new = nullptr, *dg = nullptr, *dnb = nullptr,
          *dy_ref = nullptr, *dd_alias = nullptr;
    const size_t mat_b = h_delta.size() * sizeof(float), vec_b = size_t(d) * sizeof(float);
    HIP_OK(hipMalloc(&dd, mat_b));
    HIP_OK(hipMalloc(&ddb, vec_b));
    HIP_OK(hipMalloc(&dr_ref, mat_b));
    HIP_OK(hipMalloc(&dr_new, mat_b));
    HIP_OK(hipMalloc(&dg, vec_b));
    HIP_OK(hipMalloc(&dnb, vec_b));
    HIP_OK(hipMalloc(&dy_ref, mat_b));
    HIP_OK(hipMalloc(&dd_alias, mat_b));
    HIP_OK(hipMemcpy(dd, h_delta.data(), mat_b, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dd_alias, h_delta.data(), mat_b, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(ddb, h_db.data(), vec_b, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dr_ref, h_res.data(), mat_b, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dr_new, h_res.data(), mat_b, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dg, h_g.data(), vec_b, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dnb, h_nb.data(), vec_b, hipMemcpyHostToDevice));
    VisionEpilogueKernel<<<(n * d + 255) / 256, 256, 0, stream>>>(dd, ddb, d, n * d, dr_ref);
    VisionNormKernel<<<n, 256, 0, stream>>>(dr_ref, dg, dnb, d, dy_ref);
    VisionResidualNormKernel<<<n, 256, 0, stream>>>(dd_alias, ddb, dr_new, dg, dnb, d, dd_alias);
    HIP_OK(hipStreamSynchronize(stream));
    std::vector<float> rr(h_res.size()), rn(h_res.size()), yr(h_res.size()), yn(h_res.size());
    HIP_OK(hipMemcpy(rr.data(), dr_ref, mat_b, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(rn.data(), dr_new, mat_b, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(yr.data(), dy_ref, mat_b, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(yn.data(), dd_alias, mat_b, hipMemcpyDeviceToHost));
    CHECK(std::memcmp(rr.data(), rn.data(), mat_b) == 0);
    CHECK(std::memcmp(yr.data(), yn.data(), mat_b) == 0);
    HIP_OK(hipFree(dd));
    HIP_OK(hipFree(ddb));
    HIP_OK(hipFree(dr_ref));
    HIP_OK(hipFree(dr_new));
    HIP_OK(hipFree(dg));
    HIP_OK(hipFree(dnb));
    HIP_OK(hipFree(dy_ref));
    HIP_OK(hipFree(dd_alias));
  }
  // 0-ULP parity of MuseTileSiluPanelKernel<128/256> vs HalfOut + MuseSiluMulHalfPackPanelKernel (bf16_act false/true).
  for (bool bf16_act : {false, true}) {
    for (int rows : {128, 137, 192, 257}) {
      const int in_d = 256, out_d = 256;
      const int panel_r = MusePanelRows(rows);
      uint32_t s = 0x33a1b2c3u ^ uint32_t(rows) ^ (bf16_act ? 0x100u : 0u);
      auto rf = [&](float a) {
        s = s * 1664525u + 1013904223u;
        return (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * a;
      };
      std::vector<uint16_t> h_xp(size_t(panel_r) * in_d), h_wt(size_t(out_d) * in_d);
      std::vector<__half> h_svh(out_d), h_dsuh(out_d), h_g(size_t(rows) * out_d);
      for (auto& v : h_xp) { const __half h = __float2half(rf(0.5f)); std::memcpy(&v, &h, 2); }
      for (auto& v : h_wt) { const __half h = __float2half(rf(0.5f)); std::memcpy(&v, &h, 2); }
      for (auto& v : h_svh) v = __float2half(rf(1.2f));
      for (auto& v : h_dsuh) v = __float2half(rf(1.2f));
      for (auto& v : h_g) v = __float2half(rf(2.0f));
      uint16_t *dxp = nullptr, *dwt = nullptr, *dp_ref = nullptr, *dp_new = nullptr;
      __half *dsvh = nullptr, *ddsuh = nullptr, *dg = nullptr, *du = nullptr;
      const size_t pan_b = size_t(panel_r) * out_d * sizeof(uint16_t);
      HIP_OK(hipMalloc(&dxp, h_xp.size() * 2));
      HIP_OK(hipMalloc(&dwt, h_wt.size() * 2));
      HIP_OK(hipMalloc(&dsvh, size_t(out_d) * 2));
      HIP_OK(hipMalloc(&ddsuh, size_t(out_d) * 2));
      HIP_OK(hipMalloc(&dg, h_g.size() * 2));
      HIP_OK(hipMalloc(&du, h_g.size() * 2));
      HIP_OK(hipMalloc(&dp_ref, pan_b));
      HIP_OK(hipMalloc(&dp_new, pan_b));
      HIP_OK(hipMemcpy(dxp, h_xp.data(), h_xp.size() * 2, hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(dwt, h_wt.data(), h_wt.size() * 2, hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(dsvh, h_svh.data(), size_t(out_d) * 2, hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(ddsuh, h_dsuh.data(), size_t(out_d) * 2, hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(dg, h_g.data(), h_g.size() * 2, hipMemcpyHostToDevice));
      HIP_OK(hipMemset(dp_ref, 0xA5, pan_b));
      HIP_OK(hipMemset(dp_new, 0x5A, pan_b));
      const int blk256 = ((rows + 255) / 256) * (out_d >> 7);
      MuseTileProductKernel<256, false, true><<<blk256, 256, 0, stream>>>(
          dxp, dwt, dsvh, du, out_d, in_d, rows, out_d);
      MuseSiluMulHalfPackPanelKernel<<<dim3(out_d / 128, panel_r / 16), 256, 0, stream>>>(
          dg, du, ddsuh, reinterpret_cast<crucible::U32x4*>(dp_ref), out_d, rows, bf16_act);
      MuseTileSiluPanelKernel<256><<<blk256, 256, 0, stream>>>(
          dxp, dwt, dsvh, dg, ddsuh, dp_new, out_d, in_d, rows, bf16_act);
      HIP_OK(hipStreamSynchronize(stream));
      std::vector<uint16_t> pr(size_t(panel_r) * out_d), pn(size_t(panel_r) * out_d);
      HIP_OK(hipMemcpy(pr.data(), dp_ref, pan_b, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(pn.data(), dp_new, pan_b, hipMemcpyDeviceToHost));
      CHECK(std::memcmp(pr.data(), pn.data(), pan_b) == 0);

      HIP_OK(hipMemset(dp_ref, 0xA5, pan_b));
      HIP_OK(hipMemset(dp_new, 0x5A, pan_b));
      const int blk128 = ((rows + 127) / 128) * (out_d >> 7);
      MuseTileProductKernel<128, false, true><<<blk128, 128, 0, stream>>>(
          dxp, dwt, dsvh, du, out_d, in_d, rows, out_d);
      MuseSiluMulHalfPackPanelKernel<<<dim3(out_d / 128, panel_r / 16), 256, 0, stream>>>(
          dg, du, ddsuh, reinterpret_cast<crucible::U32x4*>(dp_ref), out_d, rows, bf16_act);
      MuseTileSiluPanelKernel<128><<<blk128, 128, 0, stream>>>(
          dxp, dwt, dsvh, dg, ddsuh, dp_new, out_d, in_d, rows, bf16_act);
      HIP_OK(hipStreamSynchronize(stream));
      HIP_OK(hipMemcpy(pr.data(), dp_ref, pan_b, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(pn.data(), dp_new, pan_b, hipMemcpyDeviceToHost));
      CHECK(std::memcmp(pr.data(), pn.data(), pan_b) == 0);
      HIP_OK(hipFree(dxp));
      HIP_OK(hipFree(dwt));
      HIP_OK(hipFree(dsvh));
      HIP_OK(hipFree(ddsuh));
      HIP_OK(hipFree(dg));
      HIP_OK(hipFree(du));
      HIP_OK(hipFree(dp_ref));
      HIP_OK(hipFree(dp_new));
    }
  }
  std::printf("[muse] VisionResidualNorm + MuseTileSiluPanel 0-ULP parity OK\n");
  HIP_OK(hipStreamDestroy(stream));

  std::string plugin_path;
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    plugin_path = argv[1];
  } else {
    const fs::path auto_so = fs::path(argv[0]).parent_path().parent_path() / "lib/libcrucible_muse_glimmer.so";
    if (fs::exists(auto_so)) plugin_path = auto_so.string();
  }
  if (!plugin_path.empty()) {
    RunPluginTurnEndSuite(tmp, plugin_path);
  }
  fs::remove_all(tmp);

  // 0-ULP parity of MuseAttnPrefillGqa8Kernel vs MuseAttnPrefillGqa4Kernel (full & SWA, R=337, pos0=512).
  {
    constexpr int R = 337, pos0 = 512, QH = 32, KVH = 2, HD = 128, SWA = 2048;
    const int k_total = pos0 + R;
    std::vector<float> hq(size_t(R) * QH * HD), hgate(size_t(R) * QH * HD);
    std::vector<uint16_t> hk(size_t(k_total) * KVH * HD), hv(size_t(k_total) * KVH * HD);
    for (size_t i = 0; i < hq.size(); ++i) {
      hq[i] = std::sin(float((i * 13 + 7) % 1009) * 0.01f) * 0.4f;
      hgate[i] = std::cos(float((i * 17 + 3) % 997) * 0.01f) * 0.5f;
    }
    auto to_bf16 = [](float x) -> uint16_t {
      uint32_t u = 0;
      std::memcpy(&u, &x, sizeof(u));
      return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    for (size_t i = 0; i < hk.size(); ++i) {
      hk[i] = to_bf16(std::sin(float((i * 29 + 11) % 1013) * 0.01f) * 0.35f);
      hv[i] = to_bf16(std::cos(float((i * 31 + 5) % 1019) * 0.01f) * 0.35f);
    }
    float *dq = nullptr, *dgate = nullptr, *do4 = nullptr, *do16 = nullptr;
    uint16_t *dk = nullptr, *dv = nullptr;
    HIP_OK(hipMalloc(&dq, hq.size() * sizeof(float)));
    HIP_OK(hipMalloc(&dgate, hgate.size() * sizeof(float)));
    HIP_OK(hipMalloc(&do4, hq.size() * sizeof(float)));
    HIP_OK(hipMalloc(&do16, hq.size() * sizeof(float)));
    HIP_OK(hipMalloc(&dk, hk.size() * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&dv, hv.size() * sizeof(uint16_t)));
    HIP_OK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dgate, hgate.data(), hgate.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dk, hk.data(), hk.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dv, hv.data(), hv.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    MuseKvView<uint16_t> kv_view{};
    kv_view.k = dk;
    kv_view.v = dv;
    const float scale = 1.0f / std::sqrt(float(HD));
    DeviceArena pool(16u << 20);
    GuardedPageTables tables;
    const auto paged = PagedCopy(pool, tables, kv_view, k_total, KVH * HD);
    // Rows of the current chunk. Any other values than the ring show which source a kernel reads.
    const auto* chunk_k = pool.UploadVector(RandomFloats(size_t(R) * KVH * HD, 0.35f));
    const auto* chunk_v = pool.UploadVector(RandomFloats(size_t(R) * KVH * HD, 0.35f));
    struct Case {
      bool full, chunk;
      int window, cap;
    };
    for (const Case c : {Case{true, false, SWA, k_total}, Case{false, false, SWA, k_total}, Case{false, true, SWA, k_total},
                         Case{false, false, 300, 700}, Case{false, true, 300, 700},
                         // The keys of 16 query rows can wrap the ring more than once.
                         Case{false, false, 300, 300}, Case{false, true, 300, 300}, Case{false, false, 20, 20},
                         Case{false, false, 7, 7}, Case{false, true, 7, 7}}) {
      for (bool bf16_act : {false, true}) {
        const float* rows_k = c.chunk ? chunk_k : nullptr;
        const float* rows_v = c.chunk ? chunk_v : nullptr;
        MuseAttnPrefillGqa4Kernel<uint16_t><<<dim3((R + 15) / 16, QH / 4), 128>>>(
            dq, dgate, kv_view, rows_k, rows_v, R, pos0, QH, KVH, scale, c.window, c.cap, c.full, bf16_act, do4);
        MuseAttnPrefillGqa8Kernel<uint16_t><<<dim3((R + 15) / 16, QH / 8), 256>>>(
            dq, dgate, c.full ? paged : kv_view, rows_k, rows_v, R, pos0, QH, KVH, scale, c.window, c.cap, c.full,
            bf16_act, do16);
        HIP_OK(hipDeviceSynchronize());
        std::vector<float> ho4(hq.size()), ho16(hq.size());
        HIP_OK(hipMemcpy(ho4.data(), do4, hq.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(ho16.data(), do16, hq.size() * sizeof(float), hipMemcpyDeviceToHost));
        if (std::memcmp(ho4.data(), ho16.data(), hq.size() * sizeof(float)) != 0) {
          std::fprintf(stderr, "FAIL: MuseAttnPrefillGqa8 0-ULP parity mismatch (full=%d chunk=%d cap=%d bf16=%d)\n",
                       int(c.full), int(c.chunk), c.cap, int(bf16_act));
          ++g_failures;
        }
      }
    }
    HIP_OK(hipFree(dq));
    HIP_OK(hipFree(dgate));
    HIP_OK(hipFree(do4));
    HIP_OK(hipFree(do16));
    HIP_OK(hipFree(dk));
    HIP_OK(hipFree(dv));
    std::printf("  [PASS] MuseAttnPrefillGqa8Kernel 0-ULP parity (paged full, SWA, ring wrap, chunk rows, bf16=0/1)\n");
  }

  if (g_failures == 0) {
    std::printf("PASS: test_muse_glimmer_gpu_parity (all suites passed)\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: %d failures in test_muse_glimmer_gpu_parity\n", g_failures);
  return 1;
}
