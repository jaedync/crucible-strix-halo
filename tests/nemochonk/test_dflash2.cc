// SPDX-License-Identifier: Apache-2.0
// Pure-host C++20 unit, sanitizer, and property tests for NemoChonk DFlash2 drafters:
//   - config.json parsing for all four real HF checkpoints (tlwu readout, sh0wie/TensorFold
//     block_readout BF16, abliter8-ai EXL3-8bpw) and fail-closed rejection cases
//   - safetensors validation & loading for 81-tensor BF16, 219-tensor full EXL3 mul1, and
//     189-tensor mixed EXL3 checkpoints
//   - CPU reference math: readout vs block_readout sublayer mapping, causal vs bidirectional
//     intra-block attention, conv_kernel_size 2 vs 4, RoPE vs no_rope_layers, SWA + full_attention
//     ring state machine fuzzing, CandidateSelector linear + coupled sampled + best-first tree
//     planning (M = 4, 6, 8, 12, 16), and 100%-lossless target verification parity.
#include "../../engine/model/nemochonk/dflash2_cpu_forward.h"
#include "../../engine/ffi/nemochonk_backend.h"
#include "../../engine/model/nemochonk/dflash2_geometry.h"
#include "../../engine/model/nemochonk/dflash2_pack.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/inotify.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::nemochonk;

namespace {

#define CHECK(cond)                                                               \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
      std::exit(1);                                                               \
    }                                                                             \
  } while (false)

template <class Fn>
void ExpectThrow(Fn&& fn, const char* what) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  std::fprintf(stderr, "FAIL: expected exception for %s\n", what);
  std::exit(1);
}

// A checkpoint path can name a FIFO. Turn an open that blocks into a failure instead of a stuck test run.
struct HangGuard {
  HangGuard() { alarm(60); }
  HangGuard(const HangGuard&) = delete;
  HangGuard& operator=(const HangGuard&) = delete;
  ~HangGuard() { alarm(0); }
};

void WriteText(const fs::path& path, const std::string& text) {
  std::ofstream f(path, std::ios::binary);
  f << text;
  CHECK(f.good());
}

struct TensorBlob {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void WriteSafetensors(const fs::path& path, const std::vector<TensorBlob>& blobs) {
  std::string header = "{";
  uint64_t off = 0;
  for (size_t i = 0; i < blobs.size(); ++i) {
    const auto& b = blobs[i];
    if (i > 0) header += ",";
    header += "\"" + b.name + "\":{\"dtype\":\"" + b.dtype + "\",\"shape\":[";
    for (size_t d = 0; d < b.shape.size(); ++d) {
      if (d > 0) header += ",";
      header += std::to_string(b.shape[d]);
    }
    header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + b.bytes.size()) + "]}";
    off += b.bytes.size();
  }
  header += "}";
  std::ofstream f(path, std::ios::binary);
  CHECK(bool(f));
  const uint64_t hlen = header.size();
  uint8_t len8[8];
  for (int i = 0; i < 8; ++i) len8[i] = uint8_t((hlen >> (8 * i)) & 0xFFu);
  f.write(reinterpret_cast<const char*>(len8), 8);
  f.write(header.data(), std::streamsize(header.size()));
  for (const auto& b : blobs) {
    if (!b.bytes.empty()) f.write(reinterpret_cast<const char*>(b.bytes.data()), std::streamsize(b.bytes.size()));
  }
  CHECK(bool(f));
}

TensorBlob MakeBf16(const std::string& name, const std::vector<int64_t>& shape, std::mt19937& rng, float scale,
                    float bias = 0.0f) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<uint8_t> bytes(n * sizeof(uint16_t));
  for (size_t i = 0; i < n; ++i) {
    const uint16_t h = crucible::exl3_host::F32ToBf16Bits(bias + dist(rng));
    std::memcpy(bytes.data() + i * 2, &h, 2);
  }
  return {name, "BF16", shape, std::move(bytes)};
}

TensorBlob MakeF16(const std::string& name, const std::vector<int64_t>& shape, std::mt19937& rng, float scale) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<uint8_t> bytes(n * sizeof(uint16_t));
  for (size_t i = 0; i < n; ++i) {
    const uint16_t h = crucible::exl3_host::F32ToHalfBits(dist(rng));
    std::memcpy(bytes.data() + i * 2, &h, 2);
  }
  return {name, "F16", shape, std::move(bytes)};
}

void AppendExl3(std::vector<TensorBlob>& blobs, const std::string& prefix, int in_dim, int out_dim, int k,
                std::mt19937& rng) {
  const int A = in_dim / 16;
  const int B = out_dim / 16;
  const int words_u16 = crucible::TileDwords(k) * 2;
  std::vector<uint8_t> tr(size_t(A) * size_t(B) * size_t(words_u16) * 2);
  for (auto& b : tr) b = uint8_t(rng() & 0xFFu);
  blobs.push_back({prefix + ".trellis", "I16", {A, B, words_u16}, std::move(tr)});

  std::vector<uint8_t> suh(size_t(in_dim) * 2), svh(size_t(out_dim) * 2);
  for (int i = 0; i < in_dim; ++i) {
    const uint16_t h = crucible::exl3_host::F32ToHalfBits((rng() & 1u) ? 0.5f : -0.5f);
    std::memcpy(suh.data() + i * 2, &h, 2);
  }
  for (int o = 0; o < out_dim; ++o) {
    const uint16_t h = crucible::exl3_host::F32ToHalfBits((rng() & 1u) ? 0.08f : -0.08f);
    std::memcpy(svh.data() + o * 2, &h, 2);
  }
  blobs.push_back({prefix + ".suh", "F16", {in_dim}, std::move(suh)});
  blobs.push_back({prefix + ".svh", "F16", {out_dim}, std::move(svh)});

  std::vector<uint8_t> mul1(4);
  const uint32_t marker = crucible::kMul1;
  std::memcpy(mul1.data(), &marker, 4);
  blobs.push_back({prefix + ".mul1", "I32", {}, std::move(mul1)});
}

std::vector<TensorBlob> BuildSyntheticPack(const NemoDFlashGeometry& g, bool exl3_body, bool exl3_conv_proj,
                                           int exl3_k, std::mt19937& rng) {
  std::vector<TensorBlob> blobs;
  const int D = g.hidden, R = g.selector_rank, V = g.vocab, F = g.FeatureWidth();
  const int Q = g.QDim(), KV = g.KvDim(), I = g.intermediate, HD = g.head_dim, NC = g.ConvProjOut();

  if (exl3_body) {
    blobs.push_back(MakeF16("candidate_selector.hidden_projection.weight", {R, D}, rng, 0.02f));
  } else {
    blobs.push_back(MakeBf16("candidate_selector.hidden_projection.weight", {R, D}, rng, 0.02f));
  }
  blobs.push_back(MakeBf16("candidate_selector.predecessor_codebook", {V, R}, rng, 0.05f));
  blobs.push_back(MakeBf16("candidate_selector.successor_codebook", {V, R}, rng, 0.05f));
  blobs.push_back(MakeBf16("hidden_norm.weight", {D}, rng, 0.02f, 1.0f));
  blobs.push_back(MakeBf16("norm.weight", {D}, rng, 0.02f, 1.0f));

  auto add_lin = [&](const std::string& prefix, int in_d, int out_d, bool use_exl3) {
    if (use_exl3) {
      AppendExl3(blobs, prefix, in_d, out_d, exl3_k, rng);
    } else {
      blobs.push_back(MakeBf16(prefix + ".weight", {out_d, in_d}, rng, 0.02f));
    }
  };
  add_lin("fc", F, D, exl3_body);

  for (int l = 0; l < g.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    blobs.push_back(MakeBf16(p + "attention_conv.base_kernel", {2, g.conv_taps, D}, rng, 0.02f, 0.25f));
    add_lin(p + "attention_conv.kernel_projection", D, NC, exl3_conv_proj);
    blobs.push_back(MakeBf16(p + "input_layernorm.weight", {D}, rng, 0.02f, 1.0f));
    blobs.push_back(MakeBf16(p + "mlp_conv.base_kernel", {2, g.conv_taps, D}, rng, 0.02f, 0.25f));
    add_lin(p + "mlp_conv.kernel_projection", D, NC, exl3_conv_proj);
    blobs.push_back(MakeBf16(p + "post_attention_layernorm.weight", {D}, rng, 0.02f, 1.0f));
    blobs.push_back(MakeBf16(p + "self_attn.q_norm.weight", {HD}, rng, 0.02f, 1.0f));
    blobs.push_back(MakeBf16(p + "self_attn.k_norm.weight", {HD}, rng, 0.02f, 1.0f));
    add_lin(p + "self_attn.q_proj", D, Q, exl3_body);
    add_lin(p + "self_attn.k_proj", D, KV, exl3_body);
    add_lin(p + "self_attn.v_proj", D, KV, exl3_body);
    add_lin(p + "self_attn.o_proj", Q, D, exl3_body);
    add_lin(p + "mlp.gate_proj", D, I, exl3_body);
    add_lin(p + "mlp.up_proj", D, I, exl3_body);
    add_lin(p + "mlp.down_proj", I, D, exl3_body);
  }
  return blobs;
}

void TestRealHfConfigs() {
  // 1. Exact tlwu/NemoChonk-Nano-95B-A7B-DFlash2 config.json
  const std::string tlwu_json = R"({
    "architectures": ["DFlash2DraftModel"],
    "model_type": "qwen3",
    "hidden_size": 3072,
    "intermediate_size": 6144,
    "num_hidden_layers": 5,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "vocab_size": 262144,
    "max_position_embeddings": 1048576,
    "attention_bias": false,
    "tie_word_embeddings": false,
    "is_causal": true,
    "num_target_layers": 72,
    "sliding_window": 2048,
    "use_sliding_window": true,
    "max_window_layers": 5,
    "layer_types": [
      "sliding_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "sliding_attention"
    ],
    "dflash_config": {
      "block_size": 16,
      "mask_token_id": 999,
      "target_layer_ids": [5, 21, 39, 57, 72],
      "tap_mode": "readout",
      "conv_kernel_size": 2,
      "conv_group_size": 16,
      "selector_rank": 256,
      "selector_top_k": 32,
      "arch": "A"
    }
  })";
  const auto tlwu = ParseNemoDFlashConfigText(tlwu_json, "tlwu/config.json");
  CHECK(tlwu == kNemoDFlashTlwu);
  CHECK(tlwu.tap_mode == NemoDFlashTapMode::kReadout);
  CHECK(tlwu.is_causal);
  CHECK(tlwu.conv_taps == 2);
  CHECK(tlwu.ConvProjOut() == 768);
  CHECK(tlwu.tap_sublayer_ids[0] == 5);
  CHECK(tlwu.tap_sublayer_ids[1] == 21);
  CHECK(tlwu.tap_sublayer_ids[2] == 39);
  CHECK(tlwu.tap_sublayer_ids[3] == 57);
  CHECK(tlwu.tap_sublayer_ids[4] == 72);
  CHECK(tlwu.TapSlotForSublayer(5) == 0);
  CHECK(tlwu.TapSlotForSublayer(72) == 4);
  CHECK(tlwu.TapSlotForSublayer(6) == -1);
  for (int l = 0; l < 5; ++l) {
    CHECK(!tlwu.layer_is_full[size_t(l)]);
    CHECK(!tlwu.layer_no_rope[size_t(l)]);
    CHECK(tlwu.LayerWindow(l) == 2048);
  }
  CHECK(tlwu.RingKvBytesPerSlot() == 5ULL * 2048ULL * 2ULL * 256ULL * 2ULL);

  // 2. Exact sh0wie / TensorFold / abliter8-ai config.json (with quantization_config)
  const std::string exl3_json = R"({
    "architectures": ["DFlash2DraftModel"],
    "attention_bias": false,
    "dflash_config": {
      "block_size": 16,
      "conv_group_size": 16,
      "conv_kernel_size": 4,
      "mask_token_id": 999,
      "selector_rank": 256,
      "selector_top_k": 32,
      "tap_mode": "block_readout",
      "target_layer_ids": [0, 10, 19, 29, 39]
    },
    "draft_vocab_size": 262144,
    "dtype": "bfloat16",
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 3072,
    "intermediate_size": 12288,
    "is_causal": false,
    "layer_types": [
      "sliding_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention"
    ],
    "max_position_embeddings": 1048576,
    "no_rope_layers": [4],
    "num_attention_heads": 24,
    "num_hidden_layers": 5,
    "num_key_value_heads": 8,
    "num_target_layers": 40,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "rope_theta": 10000.0,
    "sliding_window": 4096,
    "tie_word_embeddings": false,
    "use_sliding_window": true,
    "vocab_size": 262144,
    "quantization_config": {
      "quant_method": "exl3",
      "bits": 8,
      "bpw": 8.0,
      "codebook": "mul1"
    }
  })";
  const auto br = ParseNemoDFlashConfigText(exl3_json, "abliter8/config.json");
  CHECK(br == kNemoDFlashBlockReadout);
  CHECK(br.tap_mode == NemoDFlashTapMode::kBlockReadout);
  CHECK(!br.is_causal);
  CHECK(br.conv_taps == 4);
  CHECK(br.ConvProjOut() == 1536);
  // Verified block_readout mapping: blocks [0, 10, 19, 29, 39] -> next mixer sublayers [2, 20, 36, 54, 72]
  CHECK(br.tap_sublayer_ids[0] == 2);
  CHECK(br.tap_sublayer_ids[1] == 20);
  CHECK(br.tap_sublayer_ids[2] == 36);
  CHECK(br.tap_sublayer_ids[3] == 54);
  CHECK(br.tap_sublayer_ids[4] == 72);
  for (int l = 0; l < 4; ++l) {
    CHECK(!br.layer_is_full[size_t(l)]);
    CHECK(!br.layer_no_rope[size_t(l)]);
    CHECK(br.LayerWindow(l) == 4096);
  }
  CHECK(br.layer_is_full[4]);
  CHECK(br.layer_no_rope[4]);
  CHECK(br.LayerWindow(4) == 4096);
  CHECK(br.RingKvBytesPerSlot() == 5ULL * 4096ULL * 2ULL * 1024ULL * 2ULL);

  // Verify BlockOfLayer / FirstSublayerOfBlock consistency across all 40 blocks & 72 sublayers.
  CHECK(FirstSublayerOfBlock(0) == 0);
  CHECK(FirstSublayerOfBlock(40) == 72);
  for (int b = 0; b < kNemoBlocks; ++b) {
    const int s = FirstSublayerOfBlock(b);
    CHECK(s >= 0 && s < int(kPattern.size()));
    CHECK(kPattern[size_t(s)] == 'M' || kPattern[size_t(s)] == '*');
    CHECK(BlockOfLayer(size_t(s)) == b);
    if (b > 0) CHECK(s > FirstSublayerOfBlock(b - 1));
  }

  // Fail-closed rejection cases.
  auto replace_once = [](std::string s, const std::string& from, const std::string& to) {
    const size_t pos = s.find(from);
    CHECK(pos != std::string::npos);
    s.replace(pos, from.size(), to);
    return s;
  };
  ExpectThrow([&] { (void)ParseNemoDFlashConfigText(replace_once(tlwu_json, "\"readout\"", "\"bad_mode\"")); },
              "unknown tap_mode");
  ExpectThrow([&] { (void)ParseNemoDFlashConfigText(replace_once(tlwu_json, "3072", "2048")); },
              "mismatched hidden_size");
  ExpectThrow([&] { (void)ParseNemoDFlashConfigText(replace_once(tlwu_json, "262144", "131072")); },
              "mismatched vocab_size");
  ExpectThrow([&] { (void)ParseNemoDFlashConfigText(replace_once(tlwu_json, "[5, 21, 39, 57, 72]", "[5, 21, 39, 57, 73]")); },
              "tap out of range");
  ExpectThrow([&] { (void)ParseNemoDFlashConfigText(replace_once(exl3_json, "[0, 10, 19, 29, 39]", "[0, 10, 19, 29, 40]")); },
              "block_readout tap out of range");
  ExpectThrow([&] { (void)ParseNemoDFlashConfigText(replace_once(exl3_json, "\"no_rope_layers\": [4]", "\"no_rope_layers\": [5]")); },
              "no_rope_layers out of range");
  ExpectThrow([&] { (void)ParseNemoDFlashConfigText(replace_once(exl3_json, "\"num_target_layers\": 40", "\"num_target_layers\": 72")); },
              "wrong num_target_layers for block_readout");
  ExpectThrow([&] { (void)ParseNemoDFlashConfigText(replace_once(tlwu_json, "\"num_target_layers\": 72", "\"num_target_layers\": 40")); },
              "wrong num_target_layers for readout");
  ExpectThrow([&] { (void)ParseNemoDFlashConfigText(replace_once(tlwu_json, "\"DFlash2DraftModel\"", "\"OtherModel\"")); },
              "wrong architecture");
}

NemoDFlashGeometry MakeTinyGeom(NemoDFlashTapMode mode, bool is_causal, int conv_taps, bool full_nope_last) {
  NemoDFlashGeometry g{};
  g.hidden = 128;
  g.layers = 2;
  g.q_heads = 2;
  g.kv_heads = 1;
  g.head_dim = 128;
  g.intermediate = 256;
  g.vocab = 256;
  g.block_size = 8;
  g.conv_taps = conv_taps;
  g.conv_group_size = 16;
  g.selector_rank = 16;
  g.selector_top_k = 8;
  g.mask_token_id = 255;
  g.is_causal = is_causal;
  g.sliding_window = 16;
  g.global_window = 64;
  g.layer_is_full[0] = false;
  g.layer_is_full[1] = full_nope_last;
  g.layer_no_rope[0] = false;
  g.layer_no_rope[1] = full_nope_last;
  g.tap_mode = mode;
  g.num_taps = 3;
  if (mode == NemoDFlashTapMode::kReadout) {
    g.target_layer_ids = {5, 39, 72, 0, 0, 0, 0, 0};
    g.tap_sublayer_ids = {5, 39, 72, 0, 0, 0, 0, 0};
  } else {
    g.target_layer_ids = {0, 19, 39, 0, 0, 0, 0, 0};
    g.tap_sublayer_ids = {2, 36, 72, 0, 0, 0, 0, 0};
  }
  g.rms_norm_eps = 1e-6f;
  g.rope_theta = 10000.0f;
  g.output_multiplier = 1.0f;
  g.final_logit_softcap = 0.0f;
  g.max_context = 256;
  CHECK(g.IsValid(/*allow_synthetic_target=*/true));
  return g;
}

void TestPackValidationAndLoading(const fs::path& tmp) {
  std::mt19937 rng(42);
  // 1. Dense BF16 readout (conv_taps=2)
  {
    const auto g = MakeTinyGeom(NemoDFlashTapMode::kReadout, /*is_causal=*/true, /*conv_taps=*/2, false);
    const auto p = tmp / "dense_readout.safetensors";
    WriteSafetensors(p, BuildSyntheticPack(g, false, false, 0, rng));
    const auto sum = ValidateNemoDFlashPack(p.string(), g, /*allow_synthetic_target=*/true);
    CHECK(sum.format == NemoDFlashPackFormat::kDenseBf16);
    CHECK(sum.tensor_count == 5 + 1 + 2 * 15);
    const auto w = LoadNemoDFlashWeights(p.string(), g, /*allow_synthetic_target=*/true);
    CHECK(!w.fc.IsExl3());
    CHECK(w.layers.size() == 2);
  }
  // 2. Full EXL3 mul1 K=8 including attention_conv/mlp_conv kernel_projection (matches abliter8-ai 219-tensor layout!)
  {
    // ConvProjOut = 2 * 4 * (128 / 16) = 64; for EXL3 128-alignment on conv_proj, use hidden=256 (groups=16 -> NC=128)
    auto g = MakeTinyGeom(NemoDFlashTapMode::kBlockReadout, /*is_causal=*/false, /*conv_taps=*/4, true);
    g.hidden = 256;
    g.intermediate = 256;
    CHECK(g.ConvProjOut() == 128);
    const auto p = tmp / "exl3_full.safetensors";
    WriteSafetensors(p, BuildSyntheticPack(g, true, true, 8, rng));
    const auto sum = ValidateNemoDFlashPack(p.string(), g, /*allow_synthetic_target=*/true);
    CHECK(sum.format == NemoDFlashPackFormat::kExl3Mul1);
    // 5 non-linear + 1 fc(4) + 2 layers * (6 non-linear + 9 EXL3 linears * 4 = 42) = 93 tensors
    CHECK(sum.tensor_count == 5 + 4 + 2 * 42);
    CHECK(sum.exl3_linears.size() == 1 + 2 * 9);
    const auto w = LoadNemoDFlashWeights(p.string(), g, /*allow_synthetic_target=*/true);
    CHECK(w.fc.IsExl3() && w.fc.k == 8);
    CHECK(w.layers[0].attn_conv_proj.IsExl3() && w.layers[0].attn_conv_proj.k == 8);
    CHECK(w.layers[1].mlp_conv_proj.IsExl3() && w.layers[1].mlp_conv_proj.k == 8);
  }
  // 3. Mixed EXL3 (body EXL3 K=4, conv_proj dense BF16) + negative fail-closed tests
  {
    const auto g = MakeTinyGeom(NemoDFlashTapMode::kBlockReadout, false, 4, true);
    auto blobs = BuildSyntheticPack(g, true, false, 4, rng);
    const auto p = tmp / "exl3_mixed.safetensors";
    WriteSafetensors(p, blobs);
    const auto sum = ValidateNemoDFlashPack(p.string(), g, /*allow_synthetic_target=*/true);
    CHECK(sum.format == NemoDFlashPackFormat::kExl3Mul1);
    CHECK(sum.exl3_linears.size() == 1 + 2 * 7);

    // Extra tensor must fail closed.
    auto extra = blobs;
    extra.push_back(MakeBf16("unexpected.weight", {4}, rng, 0.01f));
    const auto p_extra = tmp / "bad_extra.safetensors";
    WriteSafetensors(p_extra, extra);
    ExpectThrow([&] { (void)ValidateNemoDFlashPack(p_extra.string(), g, true); }, "extra tensor");

    // Bad mul1 marker must fail closed.
    auto bad_mul = blobs;
    for (auto& b : bad_mul) {
      if (b.name == "fc.mul1") {
        uint32_t wrong = 0xDEADBEEFu;
        std::memcpy(b.bytes.data(), &wrong, 4);
      }
    }
    const auto p_mul = tmp / "bad_mul1.safetensors";
    WriteSafetensors(p_mul, bad_mul);
    ExpectThrow([&] { (void)ValidateNemoDFlashPack(p_mul.string(), g, true); }, "bad mul1 marker");
  }
}

// SEC-12: the BF16 kernels load input rows as float4 pairs, so a width with a tail read past the activation row.
void TestProjectionWidths() {
  CHECK(kNemoDFlashTlwu.IsValid() && kNemoDFlashBlockReadout.IsValid());
  for (int width : {1, 2, 4, 8, 24, 6143, 6145, 6152}) {
    auto g = kNemoDFlashTlwu;
    g.intermediate = width;
    CHECK(!g.IsValid());
    CHECK(!g.IsValid(/*allow_synthetic_target=*/true));
  }
  // Every other projection takes hidden, taps * hidden or q_heads * head_dim as its input width.
  auto g = MakeTinyGeom(NemoDFlashTapMode::kReadout, true, 2, false);
  g.conv_group_size = 4;
  for (int hidden : {4, 12, 20, 132}) {
    g.hidden = hidden;
    CHECK(!g.IsValid(true));
  }
  for (const auto& real : {kNemoDFlashTlwu, kNemoDFlashBlockReadout}) {
    for (int in : {real.hidden, real.FeatureWidth(), real.QDim(), real.intermediate}) RequireNemoDFlashGemvWidth(in);
  }
  for (int in : {-8, 0, 1, 7, 12, 6145}) {
    ExpectThrow([&] { RequireNemoDFlashGemvWidth(in); }, "BF16 GEMV width with a tail");
  }
}

std::string ConfigJson(int layers, int64_t sliding, int64_t q_heads, int64_t kv_heads, int64_t intermediate) {
  return R"({"architectures":["DFlash2DraftModel"],"hidden_size":3072,"intermediate_size":)" +
         std::to_string(intermediate) + R"(,"num_hidden_layers":)" + std::to_string(layers) +
         R"(,"num_attention_heads":)" + std::to_string(q_heads) + R"(,"num_key_value_heads":)" +
         std::to_string(kv_heads) + R"(,"head_dim":128,"hidden_act":"silu","rms_norm_eps":1e-06,"rope_theta":10000.0,)" +
         R"("vocab_size":262144,"max_position_embeddings":1048576,"attention_bias":false,)" +
         R"("tie_word_embeddings":false,"is_causal":true,"num_target_layers":72,"sliding_window":)" +
         std::to_string(sliding) + R"(,"dflash_config":{"block_size":16,"mask_token_id":999,)" +
         R"("target_layer_ids":[5,21,39,57,72],"tap_mode":"readout","conv_kernel_size":2,"conv_group_size":16,)" +
         R"("selector_rank":256,"selector_top_k":32}})";
}

// SEC-13: 8 layers * (2^30 - 2) rows * 2^23 heads * 512 bytes is 2^65 - 2^36. In 64 bits that became -64 GiB, which
// cancelled the base model in the admission sum.
void TestSizeLimits(const fs::path& tmp) {
  const fs::path dir = tmp / "limits";
  fs::create_directories(dir);
  WriteText(dir / "model.safetensors", std::string(64, 'x'));
  auto reserve = [&](const std::string& json, int slots = 1, int window = 0) {
    WriteText(dir / "config.json", json);
    return NemoDFlashReservationBytes(dir.string(), slots, false, window);
  };
  constexpr uint64_t kRing = 5ULL * 2048ULL * 1024ULL;
  CHECK(reserve(ConfigJson(5, 2048, 16, 2, 6144)) == 64 + kNemoDFlashWorkspaceBytes + kRing);
  CHECK(reserve(ConfigJson(5, 2048, 16, 2, 6144), 8) == 64 + kNemoDFlashWorkspaceBytes + 8 * kRing);
  // The fixed workspace covers the two verified drafters. Eight target taps need 3 * 3072 more BF16 values for each
  // prompt row, and a wider MLP needs larger draft rows.
  CHECK(NemoDFlashExtraWorkspaceBytes(kNemoDFlashTlwu) == 0 && NemoDFlashExtraWorkspaceBytes(kNemoDFlashBlockReadout) == 0);
  auto wide = kNemoDFlashBlockReadout;
  wide.num_taps = 8;
  CHECK(NemoDFlashExtraWorkspaceBytes(wide) >= 3ULL * 3072 * 2 * kPromptRows);
  std::string taps = ConfigJson(5, 2048, 16, 2, 6144);
  taps.replace(taps.find("[5,21,39,57,72]"), 15, "[1,5,9,21,39,57,63,72]");
  const uint64_t extra = NemoDFlashExtraWorkspaceBytes(ParseNemoDFlashConfigText(taps, "taps"));
  CHECK(extra > 0 && reserve(taps) == 64 + kNemoDFlashWorkspaceBytes + extra + kRing);
  CHECK(reserve(ConfigJson(5, 2048, 16, 2, 32768)) > reserve(ConfigJson(5, 2048, 16, 2, 12288)));

  ExpectThrow([&] { (void)reserve(ConfigJson(8, (1LL << 30) - 2, 1LL << 23, 1LL << 23, 6144)); }, "wrapped ring size");
  ExpectThrow([&] { (void)reserve(ConfigJson(5, kDFlashMaxGlobalWindow + 1, 16, 2, 6144)); }, "sliding_window");
  ExpectThrow([&] { (void)reserve(ConfigJson(5, 2048, 256, 2, 6144)); }, "q_heads");
  ExpectThrow([&] { (void)reserve(ConfigJson(5, 2048, 256, 256, 6144)); }, "kv_heads");
  ExpectThrow([&] { (void)reserve(ConfigJson(5, 2048, 16, 2, 65536)); }, "intermediate_size");
  ExpectThrow([&] { (void)reserve(ConfigJson(9, 2048, 16, 2, 6144)); }, "num_hidden_layers");

  auto g = kNemoDFlashTlwu;
  g.max_context = 1024;  // A window can never hold more rows than the context.
  CHECK(!g.IsValid());
  g.sliding_window = g.global_window = 1024;
  CHECK(g.IsValid());

  // Unvalidated values saturate, they do not wrap to a small size.
  g = kNemoDFlashTlwu;
  g.layers = 8;
  g.sliding_window = (1 << 30) - 2;
  g.kv_heads = 1 << 23;
  CHECK(g.RingKvBytesPerSlot() == std::numeric_limits<uint64_t>::max());
  g.kv_heads = -1;
  CHECK(g.RingKvBytesPerSlot() == std::numeric_limits<uint64_t>::max());
  g.kv_heads = 1;
  g.layers = 9;
  CHECK(g.RingKvBytesPerSlot() == std::numeric_limits<uint64_t>::max());
  CHECK(NemoDFlashExtraSlotBytes(1ULL << 62, 8) == std::numeric_limits<uint64_t>::max());

  CHECK(NemoDFlashBufferBytes(4, {128, 3072}) == 1572864);
  CHECK(NemoDFlashBufferBytes(4, {0, 3072}) == 0);
  ExpectThrow([] { (void)NemoDFlashBufferBytes(2, {-1, 3072}); }, "negative buffer factor");
  ExpectThrow([] { (void)NemoDFlashBufferBytes(4, {1LL << 31, 1LL << 31, 4}); }, "wrapped buffer size");

  // Property: over random geometries the size equals exact 128-bit math, or it saturates.
  std::mt19937_64 rng(20261228);
  for (int i = 0; i < 20000; ++i) {
    NemoDFlashGeometry r{};
    r.layers = int(rng() % 9);
    r.sliding_window = int(rng() >> (33 + rng() % 31));
    r.global_window = int(rng() >> (33 + rng() % 31));
    r.kv_heads = int(rng() >> (33 + rng() % 31));
    r.head_dim = int(rng() >> (33 + rng() % 31));
    unsigned __int128 exact = 0;
    for (int l = 0; l < r.layers; ++l) {
      r.layer_is_full[size_t(l)] = (rng() & 1) != 0;
      exact += unsigned(r.LayerWindow(l));
    }
    exact *= static_cast<unsigned __int128>(r.kv_heads) * unsigned(r.head_dim) * 4;
    const uint64_t cap = std::numeric_limits<uint64_t>::max();
    CHECK(r.RingKvBytesPerSlot() == (exact > cap ? cap : uint64_t(exact)));
  }
}

// Counts how often fn opens the file. The read and close events keep two opens from merging into one event.
template <class Fn>
int CountOpens(const fs::path& path, Fn&& fn) {
  const int fd = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
  CHECK(fd >= 0 && inotify_add_watch(fd, path.c_str(), IN_OPEN | IN_ACCESS | IN_CLOSE_NOWRITE) >= 0);
  fn();
  int opens = 0;
  alignas(inotify_event) char buf[4096];
  for (ssize_t n; (n = read(fd, buf, sizeof(buf))) > 0;) {
    for (ssize_t i = 0; i < n;) {
      const auto* e = reinterpret_cast<const inotify_event*>(buf + i);
      CHECK((e->mask & IN_Q_OVERFLOW) == 0);
      opens += (e->mask & IN_OPEN) != 0;
      i += ssize_t(sizeof(inotify_event) + e->len);
    }
  }
  close(fd);
  return opens;
}

// SEC-18 and NC-07: one open and one header for each drafter file, with exact shapes on every tensor.
void TestDrafterFiles(const fs::path& tmp) {
  const fs::path dir = tmp / "snapshot", blobs = tmp / "blobs";
  fs::create_directories(dir);
  fs::create_directories(blobs);
  const auto g = MakeTinyGeom(NemoDFlashTapMode::kReadout, true, 2, false);
  std::mt19937 rng(7);
  const auto tensors = BuildSyntheticPack(g, false, false, 0, rng);
  WriteSafetensors(blobs / "weights", tensors);
  const auto regular = LoadNemoDFlashWeights((blobs / "weights").string(), g, true);

  // A Hugging Face snapshot holds relative symlinks into the blob folder.
  const fs::path model = dir / "model.safetensors", config = dir / "config.json";
  fs::create_symlink("../blobs/weights", model);
  const auto linked = LoadNemoDFlashWeights(model.string(), g, true);
  CHECK(linked.fc.dense == regular.fc.dense && linked.sel_pred == regular.sel_pred && linked.norm == regular.norm);
  WriteText(blobs / "config", ConfigJson(5, 2048, 16, 2, 6144));
  fs::create_symlink("../blobs/config", config);
  CHECK(ParseNemoDFlashConfigJson(config.string()) == kNemoDFlashTlwu);
  CHECK(NemoDFlashReservationBytes(dir.string()) > fs::file_size(model));
  // A second open could read a header that validation never saw.
  CHECK(CountOpens(model, [&] { (void)LoadNemoDFlashWeights(model.string(), g, true); }) == 1);
  CHECK(CountOpens(config, [&] { (void)ParseNemoDFlashConfigJson(config.string()); }) == 1);

  // FIFOs, folders and empty files fail at once.
  auto refuse = [&](const char* what) {
    const HangGuard guard;
    ExpectThrow([&] { (void)ParseNemoDFlashConfigJson(config.string()); }, what);
    ExpectThrow([&] { (void)LoadNemoDFlashWeights(model.string(), g, true); }, what);
    ExpectThrow([&] { (void)ValidateNemoDFlashPack(model.string(), g, true); }, what);
    ExpectThrow([&] { (void)NemoDFlashReservationBytes(dir.string()); }, what);
  };
  for (const auto& p : {model, config}) fs::remove(p);
  refuse("missing file");
  for (const auto& p : {model, config}) CHECK(mkfifo(p.c_str(), 0600) == 0);
  refuse("FIFO");
  for (const auto& p : {model, config}) CHECK(fs::remove(p) && fs::create_directory(p));
  refuse("folder");
  for (const auto& p : {model, config}) {
    fs::remove(p);
    WriteText(p, "");
  }
  refuse("empty file");
  WriteText(config, ConfigJson(5, 2048, 16, 2, 6144) + std::string(1 << 20, ' '));
  ExpectThrow([&] { (void)ParseNemoDFlashConfigJson(config.string()); }, "config.json above 1 MiB");

  // The tensor readers take the geometry shape. A header that shrinks a vector must not give a short host buffer.
  const File f((blobs / "weights").string());
  const auto h = ReadNemoDFlashSafetensorsHeader(f, "weights");
  CHECK(dflash2_pack_detail::ReadFloatF32(h, f, "norm.weight", {g.hidden}).size() == size_t(g.hidden));
  for (const std::vector<int64_t>& shape : {std::vector<int64_t>{g.hidden - 1}, {g.hidden + 1}, {1, g.hidden}, {}}) {
    ExpectThrow([&] { (void)dflash2_pack_detail::ReadFloatF32(h, f, "norm.weight", shape); }, "F32 reader shape");
    ExpectThrow([&] { (void)dflash2_pack_detail::ReadFloatAsBf16(h, f, "norm.weight", shape); }, "BF16 reader shape");
  }
  for (const char* name : {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook",
                           "hidden_norm.weight", "norm.weight", "layers.1.attention_conv.base_kernel",
                           "layers.0.input_layernorm.weight", "layers.0.mlp_conv.base_kernel",
                           "layers.1.post_attention_layernorm.weight", "layers.0.self_attn.q_norm.weight",
                           "layers.1.self_attn.k_norm.weight"}) {
    auto bad = tensors;
    for (auto& b : bad) {
      if (b.name != name) continue;
      b.shape.back() /= 2;
      b.bytes.resize(b.bytes.size() / 2);
    }
    WriteSafetensors(model, bad);
    ExpectThrow([&] { (void)LoadNemoDFlashWeights(model.string(), g, true); }, name);
    for (auto& b : bad) {
      if (b.name == name) b = {name, "I16", {1}, {0, 0}};
    }
    WriteSafetensors(model, bad);
    ExpectThrow([&] { (void)LoadNemoDFlashWeights(model.string(), g, true); }, name);
  }
}

// NC-07: a malformed header fails the load with an exception. The process and its open sessions stay alive.
void TestMalformedHeaders(const fs::path& tmp) {
  auto parse = [](const std::string& json, uint64_t payload) {
    return ParseNemoDFlashSafetensorsHeader(json, json.size(), 8 + json.size() + payload, "test");
  };
  const std::string good = R"({"x":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})";
  CHECK(parse(good, 4).tensors.size() == 1);
  for (size_t n = 0; n < good.size(); ++n) {
    ExpectThrow([&] { (void)parse(good.substr(0, n), 4); }, "truncated header JSON");
  }
  for (const char* bad : {"[]", "{\"x\":1}", "{\"x\":{\"dtype\":5}}", "{\"x\":{\"shape\":[1e9]}}", "{} {}"}) {
    ExpectThrow([&] { (void)parse(bad, 4); }, bad);
  }
  // An unknown dtype has no element size. With a zero span it used to pass the byte check.
  for (const char* bad : {R"({"x":{"dtype":"Q99","shape":[4096],"data_offsets":[0,0]}})",
                          R"({"x":{"dtype":"","shape":[],"data_offsets":[4,4]}})"}) {
    ExpectThrow([&] { (void)parse(bad, 4); }, "unknown dtype");
  }
  const auto path = tmp / "malformed.safetensors";
  const auto g = MakeTinyGeom(NemoDFlashTapMode::kReadout, true, 2, false);
  for (uint64_t n : {0ULL, 6ULL, 7ULL, 1ULL << 40, ~0ULL}) {
    std::string file(reinterpret_cast<const char*>(&n), sizeof(n));
    WriteText(path, file + "{\"x\":");
    ExpectThrow([&] { (void)LoadNemoDFlashWeights(path.string(), g, true); }, "malformed header length");
  }
}

void TestCausalBidirectionalRopeAndStateFuzz(const fs::path& tmp) {
  std::mt19937 rng(12345);
  std::normal_distribution<float> nd(0.0f, 0.3f);

  // A. Verify is_causal=true (tlwu) vs is_causal=false (sh0wie/TensorFold)
  for (bool is_causal : {true, false}) {
    const auto g = MakeTinyGeom(is_causal ? NemoDFlashTapMode::kReadout : NemoDFlashTapMode::kBlockReadout,
                                is_causal, is_causal ? 2 : 4, !is_causal);
    const auto p = tmp / (is_causal ? "causal.safetensors" : "bidir.safetensors");
    WriteSafetensors(p, BuildSyntheticPack(g, false, false, 0, rng));
    const auto w = LoadNemoDFlashWeights(p.string(), g, true);

    NemoDFlashCpuState st(g);
    std::vector<float> feats(size_t(4) * size_t(g.FeatureWidth()));
    for (float& x : feats) x = nd(rng);
    CommitNemoDFlashContext(w, feats.data(), 4, 0, &st);
    CHECK(st.end == 4 && st.valid == 4);

    std::vector<float> emb_a(size_t(g.block_size) * size_t(g.hidden));
    for (float& x : emb_a) x = nd(rng);
    auto emb_b = emb_a;
    // Perturb ONLY the last block row (row block_size - 1).
    for (int d = 0; d < g.hidden; ++d) {
      emb_b[size_t(g.block_size - 1) * size_t(g.hidden) + size_t(d)] += 5.0f;
    }
    const auto out_a = DraftNemoDFlashBlock(w, st, emb_a.data(), 4);
    const auto out_b = DraftNemoDFlashBlock(w, st, emb_b.data(), 4);
    for (float x : out_a) CHECK(std::isfinite(x));
    for (float x : out_b) CHECK(std::isfinite(x));

    // Row 0 of out corresponds to block row 1 (strictly before block_size - 1).
    float max_diff_row1 = 0.0f;
    for (int d = 0; d < g.hidden; ++d) {
      max_diff_row1 = std::max(max_diff_row1, std::fabs(out_a[size_t(d)] - out_b[size_t(d)]));
    }
    if (is_causal) {
      CHECK(max_diff_row1 == 0.0f);  // Causal intra-block attention + causal conv => zero future leakage!
    } else {
      CHECK(max_diff_row1 > 1e-4f);  // Bidirectional intra-block attention => future row affects row 1!
    }
  }

  // B. Verify no_rope_layers: layer 1 (NoPE) produces identical K regardless of pos0, while layer 0 (RoPE) rotates!
  {
    auto g = MakeTinyGeom(NemoDFlashTapMode::kBlockReadout, false, 4, /*full_nope_last=*/true);
    const auto p = tmp / "nope.safetensors";
    WriteSafetensors(p, BuildSyntheticPack(g, false, false, 0, rng));
    const auto w = LoadNemoDFlashWeights(p.string(), g, true);
    std::vector<float> feat(size_t(g.FeatureWidth()));
    for (float& x : feat) x = nd(rng);

    NemoDFlashCpuState s0(g), s1(g);
    CommitNemoDFlashContext(w, feat.data(), 1, 0, &s0);
    CommitNemoDFlashContext(w, feat.data(), 1, 7, &s1);
    const size_t off_l0_0 = s0.RowOffset(0, 0), off_l0_7 = s1.RowOffset(0, 7);
    const size_t off_l1_0 = s0.RowOffset(1, 0), off_l1_7 = s1.RowOffset(1, 7);
    float diff_l0 = 0.0f, diff_l1 = 0.0f;
    for (int i = 0; i < g.KvDim(); ++i) {
      diff_l0 = std::max(diff_l0, std::fabs(NemoDFlashBf16ToF32(s0.k[off_l0_0 + size_t(i)]) -
                                            NemoDFlashBf16ToF32(s1.k[off_l0_7 + size_t(i)])));
      diff_l1 = std::max(diff_l1, std::fabs(NemoDFlashBf16ToF32(s0.k[off_l1_0 + size_t(i)]) -
                                            NemoDFlashBf16ToF32(s1.k[off_l1_7 + size_t(i)])));
    }
    CHECK(diff_l0 > 1e-2f);  // RoPE layer 0 rotates with position!
    CHECK(diff_l1 == 0.0f);  // NoPE layer 1 is bit-identical across positions!
  }

  // C. Property/fuzz test of ring state across arbitrary commit/wrap/reset sequences (incl. EXL3 weights!)
  {
    auto g = MakeTinyGeom(NemoDFlashTapMode::kBlockReadout, false, 4, true);
    g.hidden = 256;
    g.intermediate = 256;
    g.sliding_window = 12;
    g.global_window = 24;
    const auto p = tmp / "fuzz_exl3.safetensors";
    WriteSafetensors(p, BuildSyntheticPack(g, true, true, 8, rng));
    const auto w = LoadNemoDFlashWeights(p.string(), g, true);
    NemoDFlashCpuState st(g);
    int cur_pos = 0;
    for (int step = 0; step < 30; ++step) {
      if (step == 15) {
        st.Reset();
        cur_pos = 0;
        CHECK(st.end == 0 && st.valid == 0 && st.RowsAt(0) == 0);
      }
      const int n = 1 + int(rng() % 5);
      std::vector<float> f(size_t(n) * size_t(g.FeatureWidth()));
      for (float& x : f) x = nd(rng);
      CommitNemoDFlashContext(w, f.data(), n, cur_pos, &st);
      cur_pos += n;
      CHECK(st.end == cur_pos);
      CHECK(st.RowsAt(cur_pos) == std::min(g.MaxLayerWindow(), cur_pos));
      CHECK(st.RowsAtLayer(0, cur_pos) == std::min(g.sliding_window, cur_pos));
      CHECK(st.RowsAtLayer(1, cur_pos) == std::min(g.global_window, cur_pos));
      CHECK(st.RowsAt(cur_pos + 1) == 0);
      std::vector<float> emb(size_t(g.block_size) * size_t(g.hidden));
      for (float& x : emb) x = nd(rng);
      const auto h = DraftNemoDFlashBlock(w, st, emb.data(), cur_pos);
      CHECK(h.size() == size_t(g.Proposals()) * size_t(g.hidden));
      for (float x : h) CHECK(std::isfinite(x));
    }
  }
}

void TestSelectorTreeAndLosslessVerify(const fs::path& tmp) {
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  const auto g = MakeTinyGeom(NemoDFlashTapMode::kBlockReadout, false, 4, true);
  const auto p = tmp / "sel.safetensors";
  WriteSafetensors(p, BuildSyntheticPack(g, false, false, 0, rng));
  const auto w = LoadNemoDFlashWeights(p.string(), g, true);

  const int P = g.Proposals();
  const int K = g.selector_top_k;
  const int V = g.vocab;
  std::vector<float> hidden(size_t(P) * size_t(g.hidden));
  for (float& x : hidden) x = nd(rng);
  std::vector<float> logits(size_t(P) * size_t(V));
  for (float& x : logits) x = nd(rng);

  std::vector<int> cand_ids(size_t(P) * size_t(K));
  std::vector<float> unary(size_t(P) * size_t(K));
  DFlashTopKFromLogits(g, logits.data(), P, cand_ids.data(), unary.data());
  const auto hproj = DFlashSelectorHidden(w, hidden.data(), P);

  // Verify top-K ordering (value desc, id asc).
  for (int e = 0; e < P; ++e) {
    for (int c = 1; c < K; ++c) {
      const float a = unary[size_t(e * K + c - 1)], b = unary[size_t(e * K + c)];
      const int ia = cand_ids[size_t(e * K + c - 1)], ib = cand_ids[size_t(e * K + c)];
      CHECK(a > b || (a == b && ia < ib));
    }
  }

  // Test linear walk AND best-first tree planner across budgets M in {4, 6, 8, 12, 16}
  // (capped by block_size=8 for tiny, plus test full block_size=16 geometry below).
  const int anchor = 42;
  const auto scores = BuildDFlashLattice(w, hproj.data(), cand_ids.data(), unary.data(), P, anchor);
  std::vector<int> path(static_cast<size_t>(P)), linear_tokens(static_cast<size_t>(P));
  DFlashGreedyWalk(g, scores.data(), cand_ids.data(), P, path.data(), linear_tokens.data());
  for (int tok : linear_tokens) CHECK(tok >= 0 && tok < V);

  // Coupled Gumbel-max sampled walk + best-first tree planner on full block_size=16 geometry
  NemoDFlashGeometry g16 = g;
  g16.block_size = 16;
  const int P16 = g16.Proposals();
  std::vector<int> cids16(size_t(P16) * size_t(K));
  std::vector<float> unary16(size_t(P16) * size_t(K));
  std::vector<float> logits16(size_t(P16) * size_t(V));
  for (float& x : logits16) x = nd(rng);
  DFlashTopKFromLogits(g16, logits16.data(), P16, cids16.data(), unary16.data());
  std::vector<float> hproj16(size_t(P16) * size_t(g16.selector_rank));
  for (float& x : hproj16) x = nd(rng);

  for (int M : {4, 6, 8, 12, 16}) {
    for (double temp : {0.0, 1.0}) {
      NemoDFlashTreeOptions opts{};
      opts.max_nodes = M - 1;
      opts.temperature = temp;
      opts.seed = 0x123456789ABCDEFULL;
      opts.pos = 10;
      const auto tree = PlanNemoDFlashTree(g16, w, hproj16.data(), cids16.data(), unary16.data(), anchor, opts);
      CHECK(tree.Valid());
      CHECK(tree.count >= 2 && tree.count <= M);
      CHECK(tree.tokens[0] == anchor);

      // Verify tree converts cleanly to dflash::Tree and dflash::Layout.
      crucible::dflash::Tree full_tree;
      full_tree.tokens[0] = tree.tokens[0];
      for (int r = 1; r < tree.count; ++r) {
        full_tree.Add(tree.fork.Parent(r), tree.tokens[r]);
      }
      CHECK(full_tree.Valid());
      const auto paths = crucible::dflash::Layout(full_tree);
      CHECK(paths.depth[0] == 0);

      // Verify 100%-lossless target walk matches serial AR with KeyedUniform!
      auto fake_target_draw = [&](int offset) -> int {
        // Synthetic deterministic target distribution depending ONLY on logical position (pos + offset).
        const uint64_t pos = uint64_t(opts.pos + offset);
        if (temp == 0.0) {
          return int((pos * 37u + 13u) % uint64_t(V));
        }
        int best_id = 0;
        double best_sc = -1e30;
        for (int v = 0; v < V; ++v) {
          const double logit = std::sin(double(pos * 17 + uint64_t(v) * 3)) * 2.0;
          const double u = crucible::sampling::KeyedUniform(opts.seed, pos, v);
          const double sc = logit / temp - std::log(-std::log(u));
          if (sc > best_sc) {
            best_sc = sc;
            best_id = v;
          }
        }
        return best_id;
      };
      std::vector<int> spec_emitted;
      const int last_row = crucible::dflash::Walk(
          full_tree,
          [&](int /*row*/, int offset) { return fake_target_draw(offset); },
          [&](int tok, bool /*matched*/) {
            spec_emitted.push_back(tok);
            return false;
          });
      CHECK(last_row >= 0 && last_row < full_tree.count);
      CHECK(!spec_emitted.empty());
      for (size_t k = 0; k < spec_emitted.size(); ++k) {
        CHECK(spec_emitted[k] == fake_target_draw(int(k)));
      }
    }
  }
}

// A model without the wide kernels serves DecodeBatchWide through DecodeBatch. The fork must arrive whole: Path() and
// Depth() read the parents only when `branched` is set.
void TestWideDecodeKeepsTheBranches() {
  struct BranchingModel final : Model {
    TreeFork fork;
    void DecodeBatch(std::span<const DecodeRow>, const AcceptRows& accept) override {
      const std::array<int, 4> input{5, 6, 7, 8};
      accept(0, 0, input, fork);
    }
    void Reset() override {}
    size_t SnapshotBytes(int, bool) const override { return 0; }
    void Transfer(int, uint8_t*, bool, bool) override {}
    void Readout() override {}
    void Save() override {}
    void Rollback(std::span<const int>, int) override {}
    void Synchronize() override {}
    std::vector<int> Propose(int, int, int) override { return {}; }
    void Target(std::span<const int>, int, int) override {}
    void Commit(std::span<const int>, int, bool) override {}
    std::span<const float> Logits(int) override { return {}; }
  } model;
  const TreeFork forks[] = {TreeFork{}, TreeFork::Legacy(0, 2), TreeFork::Legacy(0, 2, 1), TreeFork::Siblings()};
  for (const TreeFork& fork : forks) {
    model.fork = fork;
    int calls = 0;
    model.DecodeBatchWide({}, [&](int, int, std::span<const int> input, DFlashTreeFork wide) {
      ++calls;
      CHECK(NarrowDFlashFork(wide) == fork);
      for (int row = 0; row < int(input.size()); ++row) CHECK(wide.Depth(row) == fork.Depth(row));
      return 1;
    });
    CHECK(calls == 1);
  }
}

void TestCoupledGumbelPositionAndNemoSessionDFlash2() {
  using namespace crucible::ffi;
  // 1. Verify PlanNemoDFlashTree couples Gumbel noise at exact target draw position (pos + 1 + slot).
  NemoDFlashGeometry g = MakeTinyGeom(NemoDFlashTapMode::kBlockReadout, /*is_causal=*/false, /*conv_taps=*/2,
                                      /*full_nope_last=*/false);
  g.block_size = 16;
  NemoDFlashHostWeights w{};
  w.geom = g;
  w.sel_pred.assign(size_t(g.vocab) * size_t(g.selector_rank), 0);
  w.sel_succ.assign(size_t(g.vocab) * size_t(g.selector_rank), 0);
  const int P = g.Proposals(), K = g.selector_top_k;
  std::vector<float> hproj(size_t(P) * size_t(g.selector_rank), 0.0f);
  std::vector<int> cids(size_t(P) * size_t(K), 0);
  std::vector<float> unary(size_t(P) * size_t(K), 0.0f);
  for (int e = 0; e < P; ++e) {
    for (int c = 0; c < K; ++c) {
      cids[size_t(e * K + c)] = (e * 11 + c * 7 + 3) % g.vocab;
      unary[size_t(e * K + c)] = 1.0f - 0.05f * float(c);
    }
  }
  NemoDFlashTreeOptions opts{};
  opts.max_nodes = 4;
  opts.root_branch = 1;
  opts.deep_branch = 1;
  opts.min_prob = 0.0f;
  opts.temperature = 1.0;
  opts.seed = 0xCAFEBABE1234ULL;
  opts.pos = 17;
  const auto coupled = PlanNemoDFlashTree(g, w, hproj.data(), cids.data(), unary.data(), 5, opts);
  CHECK(coupled.count == 5);
  for (int slot = 0; slot < 4; ++slot) {
    int want_id = -1;
    double best = -INFINITY;
    for (int c = 0; c < K; ++c) {
      const int cid = cids[size_t(slot * K + c)];
      const double u = crucible::sampling::KeyedUniform(opts.seed, uint64_t(opts.pos + 1 + slot), cid);
      const double sc = double(unary[size_t(slot * K + c)]) / opts.temperature - std::log(-std::log(u));
      if (sc > best) {
        best = sc;
        want_id = cid;
      }
    }
    CHECK(coupled.tokens[size_t(slot + 1)] == want_id);
  }

  // 2. End-to-end NemoSession with FakeDFlashModel: M=16 linear + M=16 tree + C=4 batched + tenant isolation.
  struct FakeDFlashModel final : Model {
    bool tree_mode = false;
    int selected = 0;
    bool allow_routed_reuse = false;
    bool vision_enabled = false;
    size_t fake_expected_snap_bytes = 0;
    std::array<int, kMaxSlots> reset_calls{};
    std::array<int, kMaxSlots> rewind_calls{};
    std::array<int, kMaxSlots> save_calls{};
    std::array<int, kMaxSlots> restore_calls{};
    std::array<int, kMaxSlots> df_end{};
    std::array<std::vector<int>, kMaxSlots> slot_hist{};
    std::vector<float> logits_buf = std::vector<float>(size_t(kPackedRows) * size_t(kVocab), -10.0f);
    int logit_rows = 0;

    bool HasDFlash() const override { return true; }
    int DFlashMaxSpec() const override { return 15; }
    bool DFlashTreeEnabled() const override { return tree_mode; }
    bool ReusesRoutedReply() const override { return allow_routed_reuse; }
    bool HasVision() const override { return vision_enabled; }
    std::vector<float> EncodeVisionImage(const uint8_t*, int h, int w) override {
      return std::vector<float>(size_t(h / kVisionUnit) * size_t(w / kVisionUnit) * size_t(kWidth), 0.1f);
    }
    void PrefillWithOverrides(std::span<const int> ids, int pos, int logits, bool mtp, std::span<const int>,
                              std::span<const float>) override {
      Prefill(ids, pos, logits, mtp);
    }
    size_t DFlashExpectedSnapshotBytes(int) const override { return fake_expected_snap_bytes; }
    void Select(int s) override { selected = s; }
    void Reset() override { slot_hist[size_t(selected)].clear(); }
    void ResetDFlash(int s) override {
      ++reset_calls[size_t(s)];
      df_end[size_t(s)] = 0;
    }
    bool RewindDFlash(int s, int target_end) override {
      if (target_end < 0 || target_end > df_end[size_t(s)]) return false;
      ++rewind_calls[size_t(s)];
      df_end[size_t(s)] = target_end;
      return true;
    }
    bool SaveDFlash(int s, DFlashKvSnapshot& out) override {
      if (df_end[size_t(s)] <= 0) return false;
      ++save_calls[size_t(s)];
      out = {};
      out.end = df_end[size_t(s)];
      out.valid = df_end[size_t(s)];
      out.layers = 1;
      out.kv_dim = 4;
      out.layer_rows[0] = out.valid;
      out.k.assign(size_t(out.valid) * 4u, uint16_t(s + 1));
      out.v.assign(size_t(out.valid) * 4u, uint16_t(s + 2));
      return true;
    }
    bool RestoreDFlash(int s, const DFlashKvSnapshot& snap, int target_end) override {
      if (target_end <= 0 || target_end > snap.end) return false;
      ++restore_calls[size_t(s)];
      df_end[size_t(s)] = target_end;
      return true;
    }
    void Synchronize() override {}
    void Save() override {}
    void Rollback(std::span<const int>, int) override {}
    size_t SnapshotBytes(int, bool) const override { return sizeof(int); }
    void Transfer(int n, uint8_t* p, bool restore, bool) override {
      if (restore) {
        int len = 0;
        std::memcpy(&len, p, sizeof(len));
        slot_hist[size_t(selected)].resize(size_t(len), 7);
      } else {
        std::memcpy(p, &n, sizeof(n));
      }
    }
    void FillRowLogits(int row, int pos, int tok) {
      float* dst = logits_buf.data() + size_t(row) * size_t(kVocab);
      std::fill(dst, dst + kVocab, -20.0f);
      // Deterministic multi-modal distribution over 4 tokens in [100..200].
      const int base = 100 + ((pos * 13 + tok * 7) % 80);
      dst[base] = 5.0f;
      dst[base + 1] = 4.6f;
      dst[base + 2] = 4.2f;
      dst[base + 3] = 3.5f;
    }
    void Readout() override {
      const auto& h = slot_hist[size_t(selected)];
      FillRowLogits(0, int(h.size()) - 1, h.empty() ? 0 : h.back());
      logit_rows = 1;
    }
    void Target(std::span<const int> tokens, int pos, int rows) override {
      const int m = int(tokens.size());
      for (int r = 0; r < rows; ++r) {
        const int i = m - rows + r;
        FillRowLogits(r, pos + i, tokens[size_t(i)]);
      }
      logit_rows = rows;
      df_end[size_t(selected)] = pos + m;
    }
    void Commit(std::span<const int> tokens, int pos, bool) override {
      auto& h = slot_hist[size_t(selected)];
      h.resize(size_t(pos));
      h.insert(h.end(), tokens.begin(), tokens.end());
      df_end[size_t(selected)] = int(h.size());
    }
    std::vector<int> Propose(int, int, int) override { return {}; }
    std::span<const float> Logits(int row) override {
      CHECK(row >= 0 && row < logit_rows);
      return {logits_buf.data() + size_t(row) * size_t(kVocab), size_t(kVocab)};
    }
    void DecodeBatchWide(std::span<const DecodeRow> rows, const AcceptWideRows& accept) override {
      int offset = 0;
      std::vector<std::vector<int>> inputs(rows.size());
      std::vector<DFlashTreeFork> forks(rows.size());
      std::vector<int> offsets(rows.size());
      for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        offsets[i] = offset;
        std::vector<int> inp{r.token};
        DFlashTreeFork fk{};
        if (r.depth > 0) {
          if (tree_mode && rows.size() == 1 && r.depth >= 4) {
            // Build a 16-node (or 1+depth) tree with lateral siblings at depth 1 and depth 2!
            const int target_n = std::min(1 + r.depth, crucible::dflash::kBlockRows);
            crucible::dflash::TreeWindow<crucible::dflash::kBlockRows, crucible::dflash::kBlockRows - 1> tw;
            tw.tokens[0] = r.token;
            const int b0 = 100 + ((r.pos * 13 + r.token * 7) % 80);
            tw.Add(0, b0);
            if (tw.count < target_n) tw.Add(0, b0 + 1);
            int cur_parent = 1;
            int cur_pos = r.pos + 1;
            int cur_tok = b0;
            while (tw.count < target_n) {
              const int nb = 100 + ((cur_pos * 13 + cur_tok * 7) % 80);
              const int next_row = tw.count;
              tw.Add(cur_parent, nb);
              if (tw.count < target_n && cur_parent == 1) tw.Add(cur_parent, nb + 1);
              cur_parent = next_row;
              cur_tok = nb;
              ++cur_pos;
            }
            inp.assign(tw.tokens.begin(), tw.tokens.begin() + tw.count);
            fk = tw.fork;
          } else {
            int cur_tok = r.token;
            for (int d = 0; d < r.depth; ++d) {
              const int nxt = 100 + (((r.pos + d) * 13 + cur_tok * 7) % 80);
              inp.push_back(nxt);
              cur_tok = nxt;
            }
          }
        }
        // Score every node along its true tree depth & parent!
        int8_t path_buf[crucible::dflash::kBlockRows];
        for (int n = 0; n < int(inp.size()); ++n) {
          const int dep = fk.Path(n, path_buf);
          FillRowLogits(offset + n, r.pos + dep, inp[size_t(n)]);
        }
        offset += int(inp.size());
        inputs[i] = std::move(inp);
        forks[i] = fk;
      }
      logit_rows = offset;
      for (size_t i = 0; i < rows.size(); ++i) {
        const int end = accept(int(i), offsets[i], inputs[i], forks[i]);
        CHECK(end >= 1 && end <= int(inputs[i].size()));
        int8_t path_buf[crucible::dflash::kBlockRows];
        const int dep = forks[i].Path(end - 1, path_buf);
        std::vector<int> kept(static_cast<size_t>(dep + 1));
        for (int d = 0; d <= dep; ++d) kept[size_t(d)] = inputs[i][size_t(path_buf[d])];
        Select(rows[i].slot);
        Commit(kept, rows[i].pos, false);
      }
    }
  };

  auto run_one = [](bool tree_mode, int spec, double temp) -> std::vector<int> {
    FakeDFlashModel model;
    model.tree_mode = tree_mode;
    NemoSession sess(model, 128, /*draft=*/false, /*cache_mib=*/0, /*resume=*/false, /*slots=*/1);
    OpenRequest req;
    req.ids = {11, 22, 33, 44};
    req.max_tokens = 24;
    req.spec = spec;
    req.temperature = temp;
    req.min_p = temp > 0.0 ? 0.005 : 0.0;
    req.seed = 987654321ULL;
    req.stop_ids = {};
    req.default_stop = false;
    sess.Open(1, req);
    std::vector<int> out;
    auto collect = [&](const Events& evs) {
      for (const auto& e : evs) {
        if (e.kind == CRUCIBLE_EVENT_TOKEN) out.push_back(e.token);
      }
    };
    collect(sess.Prefill(1, {}, 0, {}));
    while (out.size() < size_t(req.max_tokens)) {
      collect(spec > 0 ? sess.SpecStep(1) : sess.Step({1}));
    }
    return out;
  };

  for (double temp : {0.0, 1.0}) {
    const auto ar = run_one(false, 0, temp);
    const auto df_lin = run_one(false, 15, temp);
    const auto df_tree = run_one(true, 15, temp);
    CHECK(ar.size() == 24);
    CHECK(df_lin == ar);
    CHECK(df_tree == ar);
  }

  // Batched C=4 with spec=15 (auto-capped to BatchDFlashDepth(4)=7 -> 4*8=32 rows) matches AR!
  {
    const auto ar = run_one(false, 0, 1.0);
    FakeDFlashModel model;
    NemoSession sess(model, 128, /*draft=*/false, /*cache_mib=*/0, /*resume=*/false, /*slots=*/4);
    std::array<std::vector<int>, 4> outs;
    for (uint64_t id = 1; id <= 4; ++id) {
      OpenRequest req;
      req.ids = {11, 22, 33, 44};
      req.max_tokens = 24;
      req.spec = 15;
      req.temperature = 1.0;
      req.min_p = 0.005;
      req.seed = 987654321ULL;
      req.default_stop = false;
      sess.Open(id, req);
    }
    auto collect = [&](const Events& evs) {
      for (const auto& e : evs) {
        if (e.kind == CRUCIBLE_EVENT_TOKEN) outs[size_t(e.request_id - 1)].push_back(e.token);
      }
    };
    collect(sess.PrefillBatch({1, 2, 3, 4}));
    while (true) {
      std::vector<uint64_t> active;
      for (uint64_t id = 1; id <= 4; ++id) {
        if (outs[size_t(id - 1)].size() < 24) active.push_back(id);
      }
      if (active.empty()) break;
      collect(sess.VerifyStep(active));
    }
    for (size_t i = 0; i < 4; ++i) CHECK(outs[i] == ar);
  }

    // Tenant isolation + prefix-cache rewind + cross-prompt snapshot restore!
  {
    FakeDFlashModel model;
    NemoSession sess(model, 128, /*draft=*/false, /*cache_mib=*/16, /*resume=*/true, /*slots=*/1);
    OpenRequest r1;
    r1.ids = {11, 22, 33, 44};
    r1.max_tokens = 2;
    r1.spec = 7;
    r1.default_stop = false;
    sess.Open(1, r1);
    CHECK(model.reset_calls[0] == 1);
    auto ev1 = sess.Prefill(1, {}, 0, {});
    model.df_end[0] = 4;
    const int t0 = ev1.front().token;
    auto ev2 = sess.SpecStep(1);
    model.df_end[0] = 5;
    const int t1 = ev2.front().token;
    // Request 1 reached max_tokens=2 and auto-released cleanly.
    // 1. Same-slot prefix rewind (prompt 4 < previous end 5): preserves DFlash2 KV with 0 resets!
    auto op_rw = sess.Open(2, r1);
    CHECK(op_rw.front().cached_tokens == 4);
    CHECK(model.reset_calls[0] == 1);
    CHECK(model.rewind_calls[0] >= 1);
    sess.Close(2);
    // 2. Interleaving prompt B overwrites slot 0, then re-opening prompt A restores from snapshot cache!
    OpenRequest rb = r1;
    rb.ids = {55, 66, 77, 88};
    sess.Open(3, rb);
    CHECK(model.reset_calls[0] == 2);
    sess.Prefill(3, {}, 0, {});
    model.df_end[0] = 4;
    sess.Close(3);
    auto op_snap = sess.Open(4, r1);
    CHECK(op_snap.front().cached_tokens == 4);
    CHECK(model.reset_calls[0] == 2);  // Restored from snapshot cache without ResetDFlash!
    CHECK(model.restore_calls[0] >= 1);
    sess.Close(4);
    // 3. Different tenant forces ResetDFlash (never reuses another tenant's ring or snapshot)!
    OpenRequest r3 = r1;
    r3.ids = {11, 22, 33, 44, t0, t1};
    r3.tenant[0] ^= 0xFF;
    sess.Open(5, r3);
    CHECK(model.reset_calls[0] == 3);
    sess.Close(5);

    // M2 regression: cache_control="bypass" must NEVER call SaveDFlash or evict live snapshots!
    const int saves_before_bypass = model.save_calls[0];
    OpenRequest rbyp = r1;
    rbyp.ids = {101, 102, 103, 104};
    rbyp.cache_control = "bypass";
    sess.Open(6, rbyp);
    sess.Prefill(6, {}, 0, {});
    model.df_end[0] = 4;
    sess.Close(6);
    CHECK(model.save_calls[0] == saves_before_bypass);
    // Original prompt A snapshot must still restore cleanly after a bypass request!
    auto op_after_byp = sess.Open(7, r1);
    CHECK(op_after_byp.front().cached_tokens == 4);
    CHECK(model.restore_calls[0] >= 2);
    sess.Close(7);
  }

  // H3 regression (routed decode NoteRoute ordering + private routed skip + image digest isolation):
  {
    FakeDFlashModel model;
    NemoSession sess(model, 128, /*draft=*/false, /*cache_mib=*/16, /*resume=*/true, /*slots=*/1);
    OpenRequest r_routed;
    r_routed.ids = {11, 22, 33, 44, kThinkStart};
    r_routed.max_tokens = 2;
    r_routed.spec = 7;
    r_routed.default_stop = false;
    r_routed.phases.in_thinking = true;
    r_routed.phases.think_end_id = kThinkEnd;
    r_routed.phases.think_moe_top_k = 14;
    r_routed.phases.think_moe_start = 4;
    r_routed.cache_control = "refresh";  // routed without reply_tenant -> private!
    sess.Open(1, r_routed);
    sess.Prefill(1, {}, 0, {});
    model.df_end[0] = 5;
    sess.SpecStep(1);
    model.df_end[0] = 6;
    // Private routed request must NOT have saved a snapshot into dflash_snaps_!
    CHECK(model.save_calls[0] == 0);
  }
  {
    // H3 regression: routed decode updates dflash_lineage.routes AFTER NoteRoute, so a native request
    // with the same token prefix cannot restore routed DFlash KV.
    FakeDFlashModel model;
    model.allow_routed_reuse = true;
    NemoSession sess(model, 128, /*draft=*/false, /*cache_mib=*/16, /*resume=*/true, /*slots=*/1);
    OpenRequest r_routed;
    r_routed.ids = {11, 22, 33, 44, kThinkStart};
    r_routed.max_tokens = 2;
    r_routed.spec = 7;
    r_routed.default_stop = false;
    r_routed.phases.in_thinking = true;
    r_routed.phases.think_end_id = kThinkEnd;
    r_routed.phases.think_moe_top_k = 14;
    r_routed.phases.think_moe_start = 4;
    sess.Open(1, r_routed);
    auto ev_p = sess.Prefill(1, {}, 0, {});
    model.df_end[0] = 5;
    const int tok0 = ev_p.front().token;
    auto ev_d = sess.SpecStep(1);
    model.df_end[0] = 6;
    const int tok1 = ev_d.front().token;
    // Request 1 hit max_tokens=2 and auto-released (saving routed lineage snapshot).
    // Now open a NATIVE request whose prompt includes the routed decode token: must NOT rewind/restore!
    OpenRequest r_native;
    r_native.ids = {11, 22, 33, 44, kThinkStart, tok0, tok1};
    r_native.max_tokens = 2;
    r_native.spec = 7;
    r_native.default_stop = false;
    const int resets_before = model.reset_calls[0];
    const int rewinds_before = model.rewind_calls[0];
    const int restores_before = model.restore_calls[0];
    sess.Open(2, r_native);
    CHECK(model.rewind_calls[0] == rewinds_before);
    CHECK(model.restore_calls[0] == restores_before);
    CHECK(model.reset_calls[0] == resets_before + 1);
    sess.Close(2);
  }
  {
    // Image digest mismatch: identical placeholder token IDs with different image digests must NOT reuse DFlash KV.
    FakeDFlashModel model;
    model.vision_enabled = true;
    NemoSession sess(model, 128, /*draft=*/false, /*cache_mib=*/16, /*resume=*/true, /*slots=*/1);
    const fs::path img_dir = fs::temp_directory_path() / "crucible-nemochonk-dflash2-img";
    fs::create_directories(img_dir);
    std::array<std::string, 2> paths, digests;
    for (int i = 0; i < 2; ++i) {
      paths[size_t(i)] = (img_dir / ("img" + std::to_string(i) + ".rgb")).string();
      std::vector<uint8_t> rgb(28u * 56u * 3u, uint8_t(30 + i * 70));
      std::ofstream(paths[size_t(i)], std::ios::binary)
          .write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
      digests[size_t(i)] = ComputeImageDigest(28, 56, rgb.data(), rgb.size());
    }
    OpenRequest ri0;
    ri0.ids = {1, 3, 10, 10, 13, 4, 7, 8};
    ri0.max_tokens = 2;
    ri0.spec = 7;
    ri0.default_stop = false;
    ri0.images = {{2, 28, 56, digests[0], paths[0]}};
    sess.Open(1, ri0);
    sess.Prefill(1, {}, 0, {});
    model.df_end[0] = 8;
    sess.Close(1);

    OpenRequest ri1 = ri0;
    ri1.images = {{2, 28, 56, digests[1], paths[1]}};
    const int resets_before = model.reset_calls[0];
    const int rewinds_before = model.rewind_calls[0];
    const int restores_before = model.restore_calls[0];
    sess.Open(2, ri1);
    CHECK(model.rewind_calls[0] == rewinds_before);
    CHECK(model.restore_calls[0] == restores_before);
    CHECK(model.reset_calls[0] == resets_before + 1);
    sess.Close(2);
    std::error_code ec_img;
    fs::remove_all(img_dir, ec_img);
  }
  {
    // L2 regression: oversized expected snapshot skips SaveDFlash D2H copy entirely.
    FakeDFlashModel model;
    model.fake_expected_snap_bytes = 85ULL << 20;
    NemoSession sess(model, 128, /*draft=*/false, /*cache_mib=*/16, /*resume=*/true, /*slots=*/1);
    OpenRequest r;
    r.ids = {11, 22, 33, 44};
    r.max_tokens = 2;
    r.spec = 7;
    r.default_stop = false;
    sess.Open(1, r);
    sess.Prefill(1, {}, 0, {});
    model.df_end[0] = 4;
    sess.Close(1);
    CHECK(model.save_calls[0] == 0);
  }

  // C1 regression: NarrowDFlashFork must preserve Branched() and all 8 parent indices.
  {
    crucible::dflash::TreeWindow<16, 15> tw;
    tw.tokens[0] = 1;
    tw.Add(0, 2);
    tw.Add(0, 3);  // lateral sibling at depth 1
    tw.Add(1, 4);
    tw.Add(2, 5);
    CHECK(tw.fork.Branched());
    const TreeFork narrow = NarrowDFlashFork(tw.fork);
    CHECK(narrow.Branched());
    for (int i = 0; i < kTreeMaxRows; ++i) CHECK(narrow.parent[i] == tw.fork.parent[i]);
    const DFlashTreeFork linear{};
    CHECK(!NarrowDFlashFork(linear).Branched());
  }

  // H4 + M3 regression: DFlash2 extra-slot KV reservation and the workspace of each prefill width.
  {
    CHECK(kNemoDFlashWorkspaceBytes == NemoDFlashWorkspaceBytes(kPromptRows));
    CHECK(NemoDFlashWorkspaceBytes(4096) == (672ULL << 20));
    // Five BF16 taps of 3072 floats for each of the 12,288 added rows.
    CHECK(NemoDFlashWorkspaceBytes(16384) == (672ULL << 20) + 377'487'360ULL);
    const uint64_t kv80 = 80ULL << 20;
    CHECK(NemoDFlashExtraSlotBytes(kv80, 1) == 0ULL);
    CHECK(NemoDFlashExtraSlotBytes(kv80, 8) == 7ULL * kv80);
  }

  // M1 regression: invalid head_dim, selector_rank > 256, and unsupported EXL3 K fail closed.
  {
    NemoDFlashGeometry g = kNemoDFlashTlwu;
    g.head_dim = 16;
    CHECK(!g.IsValid());
    g.head_dim = 48;
    CHECK(!g.IsValid());
    g = kNemoDFlashTlwu;
    g.selector_rank = 384;
    CHECK(!g.IsValid());
    CHECK(!dflash2_pack_detail::IsSupportedNemoDFlashExl3K(1));
    CHECK(!dflash2_pack_detail::IsSupportedNemoDFlashExl3K(7));
    for (int k : {2, 3, 4, 5, 6, 8}) CHECK(dflash2_pack_detail::IsSupportedNemoDFlashExl3K(k));
  }

  // H2 regression: mixed-window (sliding < global) commit, rewind, save, restore, atomic fail, and copy.
  {
    NemoDFlashGeometry g{};
    g.hidden = 64;
    g.layers = 2;
    g.q_heads = 2;
    g.kv_heads = 2;
    g.head_dim = 32;
    g.intermediate = 128;
    g.vocab = 64;
    g.block_size = 4;
    g.conv_taps = 2;
    g.conv_group_size = 16;
    g.selector_rank = 32;
    g.selector_top_k = 8;
    g.mask_token_id = 3;
    g.is_causal = false;
    g.sliding_window = 16;
    g.global_window = 32;
    g.layer_is_full[1] = true;
    g.tap_mode = NemoDFlashTapMode::kReadout;
    g.num_taps = 2;
    g.target_layer_ids = {5, 72};
    g.rms_norm_eps = 1e-6f;
    g.rope_theta = 10000.0f;
    g.output_multiplier = 1.0f;
    g.max_context = 128;
    CHECK(g.ResolveTapSublayers() && g.IsValid(/*allow_synthetic_target=*/true));

    std::mt19937 rng_h2(2026);
    const fs::path p_h2 = fs::temp_directory_path() / "crucible-nemochonk-dflash2-h2.safetensors";
    WriteSafetensors(p_h2, BuildSyntheticPack(g, false, false, 0, rng_h2));
    const auto w_h2 = LoadNemoDFlashWeights(p_h2.string(), g, /*allow_synthetic_target=*/true);
    std::error_code ec_h2;
    fs::remove(p_h2, ec_h2);

    std::vector<float> feats(40u * size_t(g.FeatureWidth()), 0.25f);
    for (size_t i = 0; i < feats.size(); ++i) feats[i] = std::sin(float(i) * 0.01f);

    NemoDFlashCpuState st(g);
    CommitNemoDFlashContext(w_h2, feats.data(), 40, 0, &st);
    CHECK(st.end == 40);
    CHECK(st.RowsAtLayer(0, 40) == 16);
    CHECK(st.RowsAtLayer(1, 40) == 32);

    // Save snapshot at end=40 before rewinding; layer 0 has [24..40) (16 rows), layer 1 has [8..40) (32 rows).
    DFlashKvSnapshot snap;
    CHECK(st.SaveSnapshot(snap));
    CHECK(st.ExpectedSnapshotBytes() == snap.Bytes());
    CHECK(snap.layer_rows[0] == 16 && snap.layer_rows[1] == 32);

    // Rewind to target_end = 28: layer 0 has ONLY 28 - 24 = 4 intact rows; layer 1 has 28 - 8 = 20 intact rows!
    CHECK(st.Rewind(28));
    CHECK(st.RowsAtLayer(0, 28) == 4);
    CHECK(st.RowsAtLayer(1, 28) == 20);
    // Out-of-range rewind (target_end <= oldest=24) fails atomically without mutating state.
    CHECK(!st.Rewind(24));
    CHECK(st.end == 28 && st.RowsAtLayer(0, 28) == 4 && st.RowsAtLayer(1, 28) == 20);

    // Restore snapshot at target_end = 26 onto a fresh state: layer 0 gets 2 rows, layer 1 gets 18 rows!
    NemoDFlashCpuState restored(g);
    CHECK(restored.RestoreSnapshot(snap, 26));
    CHECK(restored.end == 26);
    CHECK(restored.RowsAtLayer(0, 26) == 2);
    CHECK(restored.RowsAtLayer(1, 26) == 18);
    // Atomic failure: restoring at target_end = 24 (layer 0 expired) must NOT overwrite `restored`!
    CHECK(!restored.RestoreSnapshot(snap, 24));
    CHECK(restored.end == 26 && restored.RowsAtLayer(0, 26) == 2 && restored.RowsAtLayer(1, 26) == 18);

    // CopyFrom duplicates full state cleanly.
    NemoDFlashCpuState copied(g);
    copied.CopyFrom(restored);
    CHECK(copied.end == 26 && copied.RowsAtLayer(0, 26) == 2 && copied.RowsAtLayer(1, 26) == 18);
    CHECK(copied.k == restored.k && copied.v == restored.v);
  }
}

}  // namespace

int main() {
  const fs::path tmp = fs::temp_directory_path() / "crucible-nemochonk-dflash2-test";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);

  TestRealHfConfigs();
  TestPackValidationAndLoading(tmp);
  TestProjectionWidths();
  TestSizeLimits(tmp);
  TestDrafterFiles(tmp);
  TestMalformedHeaders(tmp);
  TestCausalBidirectionalRopeAndStateFuzz(tmp);
  TestSelectorTreeAndLosslessVerify(tmp);
  TestWideDecodeKeepsTheBranches();
  TestCoupledGumbelPositionAndNemoSessionDFlash2();

  fs::remove_all(tmp, ec);
  std::printf("nemochonk_dflash2_test: PASS\n");
  return 0;
}
