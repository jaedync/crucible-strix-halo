// Synthetic gfx1151 GPU parity test for GLM-5.3-Flash (Glm5NextGpuSession) image-aware prefix caching:
//   - Multimodal prefix hit past earlier image (images_encoded == 0, 0-ULP under CRUCIBLE_EXACT=1)
//   - Digest collision invalidation (same geometry/offset/token_count, different pixels -> never false-hits)
//   - Multi-image incremental turn (reuses KV past image A, runs GPU ViT ONLY on new image B)
//   - Host-RAM snapshot restore (slot_checkpoints=0) and reserved slot frontiers (slot_checkpoints=1)
//   - Mid-image boundary clamping, cache_control="bypass", tenant isolation, MTP spec=2, and batch-v1 JSON telemetry
// Links GLM5NEXT_FFI_OBJ + GLM5NEXT_KERNELS_OBJ + crucible_host (zero duplicate HSACO kernels).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../../engine/ffi/backend.h"
#include "../../engine/ffi/glm5next_backend.h"
#include "../../engine/layers/numerics.h"
#include "../../engine/model/glm5next/pack_reader.h"
#include "../../engine/model/glm5next/tensors.h"
#include "../../engine/model/glm5next/vision_cache.h"

#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible;
using namespace crucible::glm5next;
using namespace crucible::ffi;
using namespace crucible::ffi::glm5next;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

uint16_t F32ToBf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Pure host IEEE-754 float32 -> float16 RNE conversion (avoids pulling HIP device headers into this TU).
uint16_t F32ToF16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
  uint32_t frac = u & 0x7FFFFFu;
  if (exp == 128) return static_cast<uint16_t>(sign | 0x7C00u | (frac ? 0x0200u : 0u));
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
  if (exp < -24) return sign;
  if (exp < -14) {
    const uint32_t mant = (0x800000u | frac) >> static_cast<unsigned>(-14 - exp + 13);
    return static_cast<uint16_t>(sign | mant);
  }
  const uint32_t rounded = frac + 0x0FFFu + ((frac >> 13) & 1u);
  if (rounded & 0x800000u) {
    if (exp + 1 > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | static_cast<uint16_t>((exp + 16) << 10));
  }
  return static_cast<uint16_t>(sign | static_cast<uint16_t>((exp + 15) << 10) | static_cast<uint16_t>(rounded >> 13));
}

float DeterministicVal(uint64_t seed, size_t idx, float scale) {
  uint64_t x = seed * 6364136223846793005ull + idx * 1442695040888963407ull + 1ull;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdull;
  x ^= x >> 33;
  const int32_t s = static_cast<int32_t>(x & 0xFFFFu) - 32768;
  return (static_cast<float>(s) / 32768.0f) * scale;
}

struct TensorEntry {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

struct SafetensorsWriter {
  std::vector<TensorEntry> entries;

  void AddF32(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& data) {
    TensorEntry e{name, "F32", shape, std::vector<uint8_t>(data.size() * 4)};
    std::memcpy(e.bytes.data(), data.data(), e.bytes.size());
    entries.push_back(std::move(e));
  }

  void AddF16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& data) {
    TensorEntry e{name, "F16", shape, std::vector<uint8_t>(data.size() * 2)};
    auto* p = reinterpret_cast<uint16_t*>(e.bytes.data());
    for (size_t i = 0; i < data.size(); ++i) p[i] = F32ToF16(data[i]);
    entries.push_back(std::move(e));
  }

  void AddBf16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& data) {
    TensorEntry e{name, "BF16", shape, std::vector<uint8_t>(data.size() * 2)};
    auto* p = reinterpret_cast<uint16_t*>(e.bytes.data());
    for (size_t i = 0; i < data.size(); ++i) p[i] = F32ToBf16(data[i]);
    entries.push_back(std::move(e));
  }

  void AddI32Scalar(const std::string& name, uint32_t val) {
    TensorEntry e{name, "I32", {}, std::vector<uint8_t>(4)};
    std::memcpy(e.bytes.data(), &val, 4);
    entries.push_back(std::move(e));
  }

  void AddExl3Linear(const std::string& prefix, int in_dim, int out_dim, int k, uint64_t seed, bool with_bias = false) {
    const int words = (k == 25) ? 40 : (k == 35 ? 56 : 16 * k);
    const int64_t ti = in_dim / 16;
    const int64_t to = out_dim / 16;
    const size_t n_u16 = static_cast<size_t>(ti) * static_cast<size_t>(to) * static_cast<size_t>(words);

    TensorEntry tr{prefix + ".trellis", "I16", {ti, to, words}, std::vector<uint8_t>(n_u16 * 2)};
    auto* tp = reinterpret_cast<uint16_t*>(tr.bytes.data());
    uint64_t st = seed * 0x9e3779b97f4a7c15ull + 17ull;
    for (size_t i = 0; i < n_u16; ++i) {
      st = st * 6364136223846793005ull + 1442695040888963407ull;
      tp[i] = static_cast<uint16_t>(st >> 48);
    }
    entries.push_back(std::move(tr));

    std::vector<float> suh(static_cast<size_t>(in_dim));
    std::vector<float> svh(static_cast<size_t>(out_dim));
    for (int i = 0; i < in_dim; ++i) suh[static_cast<size_t>(i)] = 0.08f + DeterministicVal(seed + 1, i, 0.04f);
    for (int o = 0; o < out_dim; ++o) svh[static_cast<size_t>(o)] = 0.08f + DeterministicVal(seed + 2, o, 0.04f);
    AddF16(prefix + ".suh", {in_dim}, suh);
    AddF16(prefix + ".svh", {out_dim}, svh);
    AddI32Scalar(prefix + ".mul1", kExl3Mul1Marker);
    if (with_bias) {
      std::vector<float> b(static_cast<size_t>(out_dim));
      for (int o = 0; o < out_dim; ++o) b[static_cast<size_t>(o)] = DeterministicVal(seed + 3, o, 0.02f);
      AddF32(prefix + ".bias", {out_dim}, b);
    }
  }

  void WriteTo(const fs::path& dir) const {
    const fs::path path = dir / "model.safetensors";
    std::ostringstream hdr;
    hdr << "{";
    size_t offset = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
      const auto& e = entries[i];
      if (i > 0) hdr << ",";
      hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
      for (size_t s = 0; s < e.shape.size(); ++s) {
        if (s > 0) hdr << ",";
        hdr << e.shape[s];
      }
      hdr << "],\"data_offsets\":[" << offset << "," << (offset + e.bytes.size()) << "]}";
      offset += e.bytes.size();
    }
    hdr << "}";
    const std::string h = hdr.str();
    const uint64_t hlen = h.size();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    out.write(h.data(), static_cast<std::streamsize>(h.size()));
    for (const auto& e : entries) {
      out.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
    }

    std::ostringstream idx;
    idx << "{\"metadata\":{\"total_size\":" << offset << "},\"weight_map\":{";
    for (size_t i = 0; i < entries.size(); ++i) {
      if (i > 0) idx << ",";
      idx << "\"" << entries[i].name << "\":\"model.safetensors\"";
    }
    idx << "}}";
    std::ofstream idx_f(dir / "model.safetensors.index.json");
    idx_f << idx.str();
  }
};

void WriteSyntheticExl3Checkpoint(const fs::path& dir) {
  fs::create_directories(dir);
  const std::string cfg_json = R"({
    "architectures": ["Glm5NextForConditionalGeneration"],
    "model_type": "glm5_next",
    "image_token_id": 125,
    "video_token_id": 126,
    "image_start_token_id": 123,
    "image_end_token_id": 124,
    "quantization_config": {
      "quant_method": "exl3",
      "bits": 2.6,
      "head_bits": 6,
      "out_scales": "auto",
      "codebook": "mul1"
    },
    "text_config": {
      "model_type": "glm5_next_text",
      "hidden_size": 128,
      "num_hidden_layers": 2,
      "first_k_dense_replace": 1,
      "intermediate_size": 128,
      "vocab_size": 128,
      "max_position_embeddings": 64,
      "eos_token_id": [120, 121, 122],
      "pad_token_id": 0,
      "mhc": true,
      "hc_mult": 4,
      "hc_sinkhorn_iters": 20,
      "hc_eps": 1e-6,
      "rms_norm_eps": 1e-5,
      "layer_types": ["linear_attention", "deepseek_sparse_attention"],
      "indexer_types": ["full", "full"],
      "mlp_layer_types": ["dense", "sparse"],
      "linear_attn_config": {
        "num_heads": 2,
        "head_dim": 64,
        "short_conv_kernel_size": 4,
        "gate_lower_bound": -5.0,
        "kda_layers": [0],
        "full_attn_layers": [1]
      },
      "num_attention_heads": 2,
      "num_key_value_heads": 2,
      "q_lora_rank": 128,
      "kv_lora_rank": 128,
      "qk_head_dim": 64,
      "qk_nope_head_dim": 64,
      "qk_rope_head_dim": 0,
      "v_head_dim": 64,
      "mla_use_nope": true,
      "index_n_heads": 2,
      "index_head_dim": 64,
      "index_kpool": 4,
      "index_kpool_compress": true,
      "index_kpool_always_select_tail": true,
      "index_topk": 4,
      "indexer_rope_interleave": true,
      "index_share_for_mtp_iteration": true,
      "n_routed_experts": 3,
      "num_experts_per_tok": 3,
      "n_shared_experts": 1,
      "moe_intermediate_size": 128,
      "n_group": 1,
      "topk_group": 1,
      "norm_topk_prob": true,
      "routed_scaling_factor": 2.5,
      "scoring_func": "sigmoid",
      "topk_method": "noaux_tc",
      "swiglu_limit": 10.0,
      "num_nextn_predict_layers": 1
    },
    "vision_config": {
      "model_type": "glm5_next_vision",
      "depth": 1,
      "hidden_size": 128,
      "intermediate_size": 128,
      "num_heads": 2,
      "image_size": 8,
      "in_channels": 3,
      "patch_size": 4,
      "temporal_patch_size": 2,
      "spatial_merge_size": 2,
      "out_hidden_size": 128,
      "projection_intermediate_size": 128,
      "swiglu_limit": 10.0,
      "attention_bias": true,
      "rms_norm_eps": 1e-5
    }
  })";
  {
    std::ofstream f(dir / "config.json");
    f << cfg_json;
  }

  SafetensorsWriter w;
  uint64_t seed = 200;
  auto vec = [&](size_t n, float scale, float bias = 0.0f) {
    std::vector<float> v(n);
    ++seed;
    for (size_t i = 0; i < n; ++i) v[i] = bias + DeterministicVal(seed, i, scale);
    return v;
  };

  w.AddBf16("model.language_model.embed_tokens.weight", {128, 128}, vec(128 * 128, 0.2f));
  w.AddF32("model.language_model.norm.weight", {128}, vec(128, 0.05f, 1.0f));
  w.AddExl3Linear("lm_head", 128, 128, 6, ++seed);

  auto add_mhc = [&](const std::string& lp) {
    for (const char* tag : {"hc_attn_", "hc_ffn_"}) {
      w.AddF32(lp + tag + "base", {24}, vec(24, 0.05f));
      w.AddF32(lp + tag + "fn", {24, 512}, vec(24 * 512, 0.02f));
      w.AddF32(lp + tag + "scale", {3}, {0.1f, 0.1f, 0.1f});
    }
  };
  auto add_mla = [&](const std::string& lp) {
    const std::string ap = lp + "self_attn.";
    w.AddExl3Linear(ap + "q_a_proj", 128, 128, 4, ++seed);
    w.AddF32(ap + "q_a_layernorm.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddExl3Linear(ap + "q_b_proj", 128, 128, 4, ++seed);
    w.AddExl3Linear(ap + "kv_a_proj_with_mqa", 128, 128, 4, ++seed);
    w.AddF32(ap + "kv_a_layernorm.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddBf16(ap + "kv_b_proj.weight", {256, 128}, vec(256 * 128, 0.05f));
    w.AddExl3Linear(ap + "o_proj", 128, 128, 4, ++seed);
    w.AddExl3Linear(ap + "indexer.wq_b", 128, 128, 4, ++seed);
    w.AddBf16(ap + "indexer.wk.weight", {64, 128}, vec(64 * 128, 0.05f));
    w.AddF32(ap + "indexer.k_norm.weight", {64}, vec(64, 0.05f, 1.0f));
    w.AddF32(ap + "indexer.k_norm.bias", {64}, vec(64, 0.02f));
    w.AddF32(ap + "indexer.weights_proj.weight", {2, 128}, vec(2 * 128, 0.05f));
    w.AddF32(ap + "indexer.index_kpool_compress_ape", {4, 64}, vec(4 * 64, 0.05f));
    w.AddF16(ap + "indexer.index_kpool_compress_gate", {64, 128}, vec(64 * 128, 0.05f));
  };
  auto add_moe = [&](const std::string& lp) {
    const std::string mp = lp + "mlp.";
    w.AddF32(mp + "gate.weight", {3, 128}, vec(3 * 128, 0.1f));
    w.AddF32(mp + "gate.e_score_correction_bias", {3}, {0.02f, -0.02f, 0.01f});
    w.AddExl3Linear(mp + "shared_experts.gate_proj", 128, 128, 4, ++seed);
    w.AddExl3Linear(mp + "shared_experts.up_proj", 128, 128, 4, ++seed);
    w.AddExl3Linear(mp + "shared_experts.down_proj", 128, 128, 4, ++seed);
    w.AddExl3Linear(mp + "experts.0.gate_proj", 128, 128, 25, ++seed);
    w.AddExl3Linear(mp + "experts.0.up_proj", 128, 128, 25, ++seed);
    w.AddExl3Linear(mp + "experts.0.down_proj", 128, 128, 25, ++seed);
    w.AddExl3Linear(mp + "experts.1.gate_proj", 128, 128, 35, ++seed);
    w.AddExl3Linear(mp + "experts.1.up_proj", 128, 128, 35, ++seed);
    w.AddExl3Linear(mp + "experts.1.down_proj", 128, 128, 35, ++seed);
    w.AddExl3Linear(mp + "experts.2.gate_proj", 128, 128, 4, ++seed);
    w.AddExl3Linear(mp + "experts.2.up_proj", 128, 128, 4, ++seed);
    w.AddExl3Linear(mp + "experts.2.down_proj", 128, 128, 4, ++seed);
  };

  {
    const std::string lp = LayerPrefix(0);
    add_mhc(lp);
    w.AddF32(lp + "input_layernorm.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddF32(lp + "post_attention_layernorm.weight", {128}, vec(128, 0.05f, 1.0f));
    const std::string ap = lp + "self_attn.";
    w.AddExl3Linear(ap + "qkv_proj", 128, 384, 4, ++seed);
    w.AddExl3Linear(ap + "o_proj", 128, 128, 4, ++seed);
    w.AddF32(ap + "o_norm.weight", {64}, vec(64, 0.05f, 1.0f));
    w.AddBf16(ap + "f_a_proj.weight", {32, 128}, vec(32 * 128, 0.05f));
    w.AddBf16(ap + "f_b_proj.weight", {128, 32}, vec(128 * 32, 0.05f));
    w.AddBf16(ap + "g_a_proj.weight", {32, 128}, vec(32 * 128, 0.05f));
    w.AddBf16(ap + "g_b_proj.weight", {128, 32}, vec(128 * 32, 0.05f));
    w.AddF32(ap + "A_log", {2}, {-0.5f, -0.3f});
    w.AddBf16(ap + "b_proj.weight", {2, 128}, vec(2 * 128, 0.05f));
    w.AddF32(ap + "conv1d.weight", {384, 1, 4}, vec(384 * 4, 0.1f));
    w.AddF32(ap + "dt_bias", {128}, vec(128, 0.05f));
    w.AddExl3Linear(lp + "mlp.gate_proj", 128, 128, 4, ++seed);
    w.AddExl3Linear(lp + "mlp.up_proj", 128, 128, 4, ++seed);
    w.AddExl3Linear(lp + "mlp.down_proj", 128, 128, 4, ++seed);
  }
  {
    const std::string lp = LayerPrefix(1);
    add_mhc(lp);
    w.AddF32(lp + "input_layernorm.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddF32(lp + "post_attention_layernorm.weight", {128}, vec(128, 0.05f, 1.0f));
    add_mla(lp);
    add_moe(lp);
  }
  {
    const std::string lp = LayerPrefix(2);
    w.AddF32(lp + "enorm.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddF32(lp + "hnorm.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddExl3Linear(lp + "eh_proj", 256, 128, 4, ++seed);
    w.AddF32(lp + "shared_head.norm.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddF32(lp + "input_layernorm.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddF32(lp + "post_attention_layernorm.weight", {128}, vec(128, 0.05f, 1.0f));
    add_mla(lp);
    add_moe(lp);
  }
  {
    w.AddBf16("model.visual.patch_embed.proj.weight", {128, 3, 2, 4, 4}, vec(128 * 3 * 2 * 4 * 4, 0.04f));
    w.AddF32("model.visual.patch_embed.proj.bias", {128}, vec(128, 0.02f));
    const std::string bp = VisionBlockPrefix(0);
    w.AddF32(bp + "norm1.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddF32(bp + "norm2.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddF32(bp + "attn.q_norm.weight", {64}, vec(64, 0.05f, 1.0f));
    w.AddF32(bp + "attn.k_norm.weight", {64}, vec(64, 0.05f, 1.0f));
    w.AddExl3Linear(bp + "attn.q_proj", 128, 128, 4, ++seed, true);
    w.AddExl3Linear(bp + "attn.k_proj", 128, 128, 4, ++seed, true);
    w.AddExl3Linear(bp + "attn.v_proj", 128, 128, 4, ++seed, true);
    w.AddExl3Linear(bp + "attn.proj", 128, 128, 4, ++seed, true);
    w.AddExl3Linear(bp + "mlp.gate_proj", 128, 128, 4, ++seed, true);
    w.AddExl3Linear(bp + "mlp.up_proj", 128, 128, 4, ++seed, true);
    w.AddExl3Linear(bp + "mlp.down_proj", 128, 128, 4, ++seed, true);
    w.AddF32("model.visual.post_layernorm.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddBf16("model.visual.downsample.weight", {128, 128, 2, 2}, vec(128 * 128 * 4, 0.04f));
    w.AddF32("model.visual.downsample.bias", {128}, vec(128, 0.02f));
    w.AddExl3Linear("model.visual.merger.proj", 128, 128, 4, ++seed, false);
    w.AddF32("model.visual.merger.post_projection_norm.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddF32("model.visual.merger.post_projection_norm.bias", {128}, vec(128, 0.02f));
    w.AddExl3Linear("model.visual.merger.gate_proj", 128, 128, 4, ++seed, false);
    w.AddExl3Linear("model.visual.merger.up_proj", 128, 128, 4, ++seed, false);
    w.AddExl3Linear("model.visual.merger.down_proj", 128, 128, 4, ++seed, false);
  }
  w.WriteTo(dir);
}

struct ScopedDir {
  fs::path path;
  explicit ScopedDir(fs::path p) : path(std::move(p)) {
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~ScopedDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

Glm5NextImageInput WriteImage(const fs::path& dir, const std::string& name, int offset, int h, int w, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> rgb(static_cast<size_t>(h) * static_cast<size_t>(w) * 3u);
  for (auto& b : rgb) b = static_cast<uint8_t>(rng() & 0xFFu);
  const fs::path p = dir / name;
  std::ofstream out(p, std::ios::binary);
  out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
  out.flush();
  CHECK(out.good());
  return Glm5NextImageInput{offset, h, w, Glm5NextImageDigest(h, w, rgb.data(), rgb.size()), p.string()};
}

struct GpuTurnResult {
  std::vector<int> tokens;
  std::vector<float> prefill_logits;
  uint64_t opened_cached = 0;
  uint64_t done_cached = 0;
  uint64_t images_encoded = 0;
};

GpuTurnResult RunGpuTurn(EngineBackend& eng, Glm5NextSessionBase& sess, uint64_t req_id, const OpenRequest& req,
                         const std::vector<Glm5NextImageInput>& images) {
  GpuTurnResult out;
  const uint64_t before_enc = sess.VisionImagesEncoded();
  const Events open_evs = sess.OpenWithImages(req_id, req, images);
  for (const auto& ev : open_evs) {
    if (ev.kind == CRUCIBLE_EVENT_OPENED) out.opened_cached = ev.cached_tokens;
  }
  bool done = false;
  auto ingest = [&](const Events& evs) {
    for (const auto& ev : evs) {
      CHECK(ev.kind != CRUCIBLE_EVENT_ERROR);
      if (ev.kind == CRUCIBLE_EVENT_TOKEN) out.tokens.push_back(ev.token);
      if (ev.kind == CRUCIBLE_EVENT_DONE) {
        done = true;
        out.done_cached = ev.cached_tokens;
      }
    }
  };
  std::optional<size_t> cursor;
  while (!cursor || *cursor < req.ids.size()) {
    ingest(sess.PrefillChunk(req_id, req.ids.size(), cursor));
  }
  const int vocab = eng.Info().vocab;
  out.prefill_logits.resize(static_cast<size_t>(vocab));
  eng.CopyLogits(0, 1, out.prefill_logits.data());
  while (!done) {
    ingest(req.spec > 0 ? sess.VerifyStep({req_id}) : sess.Step({req_id}));
  }
  CHECK(out.opened_cached == out.done_cached);
  out.images_encoded = sess.VisionImagesEncoded() - before_enc;
  return out;
}

void AssertGpuParity(const GpuTurnResult& cached, const GpuTurnResult& cold, const char* tag) {
  CHECK(cached.tokens == cold.tokens);
  CHECK(cached.prefill_logits.size() == cold.prefill_logits.size() && !cached.prefill_logits.empty());
  if (crucible::NumericsExact()) {
    const bool exact = (std::memcmp(cached.prefill_logits.data(), cold.prefill_logits.data(),
                                    cached.prefill_logits.size() * sizeof(float)) == 0);
    if (!exact) {
      float max_abs = 0.0f;
      for (size_t i = 0; i < cached.prefill_logits.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(cached.prefill_logits[i] - cold.prefill_logits[i]));
      }
      std::fprintf(stderr, "FAIL %s: CRUCIBLE_EXACT=1 logit mismatch max_abs=%.6g\n", tag, max_abs);
    }
    CHECK(exact);
  } else {
    float max_abs = 0.0f;
    for (size_t i = 0; i < cached.prefill_logits.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(cached.prefill_logits[i] - cold.prefill_logits[i]));
    }
    if (max_abs > 1e-4f) {
      std::fprintf(stderr, "FAIL %s: logit mismatch max_abs=%.6g\n", tag, max_abs);
    }
    CHECK(max_abs <= 1e-4f);
  }
}

void RunSessionSuite(EngineBackend& eng, const fs::path& tmp, bool slot_checkpoints) {
  constexpr int kImgTok = 125;
  // 16x16 with unit=8 -> 4 tokens; 8x16 -> 2 tokens; 16x32 -> 8 tokens.
  const auto imgA = WriteImage(tmp, "gpu_imgA.rgb", 2, 16, 16, 1001u);
  const auto imgB = WriteImage(tmp, "gpu_imgB.rgb", 2, 16, 16, 2002u);  // identical shape, different pixels
  const auto imgC = WriteImage(tmp, "gpu_imgC.rgb", 18, 8, 16, 3003u);  // 2 tokens at [18, 20)
  const auto imgW = WriteImage(tmp, "gpu_imgW.rgb", 12, 16, 32, 4004u); // 8 tokens at [12, 20) straddling grid=16

  auto run_cold = [&](const OpenRequest& req, const std::vector<Glm5NextImageInput>& imgs) {
    SessionConfig cold_sc;
    cold_sc.slots = 1;
    cold_sc.cache_mib = 0;
    cold_sc.slot_checkpoints = false;
    auto s = eng.CreateSession(cold_sc);
    return RunGpuTurn(eng, dynamic_cast<Glm5NextSessionBase&>(*s), 1, req, imgs);
  };

  SessionConfig sc;
  sc.slots = 2;
  sc.cache_mib = 32;
  sc.host_reserve_mib = 0;
  sc.cache_probation = false;
  sc.slot_checkpoints = slot_checkpoints;
  auto s = eng.CreateSession(sc);
  auto& sess = dynamic_cast<Glm5NextSessionBase&>(*s);

  // 1. Follow-up turn reuse past image A (images_encoded == 0, 0-ULP under CRUCIBLE_EXACT=1).
  OpenRequest r1;
  r1.ids = {5, 6, kImgTok, kImgTok, kImgTok, kImgTok, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};  // len=18 -> cut=16
  r1.max_tokens = 3;
  r1.default_stop = false;
  const auto t1 = RunGpuTurn(eng, sess, 1, r1, {imgA});
  CHECK(t1.opened_cached == 0 && t1.images_encoded == 1);
  AssertGpuParity(t1, run_cold(r1, {imgA}), "turn1_imgA");

  OpenRequest r2 = r1;
  r2.ids.insert(r2.ids.end(), {19, 20, 21, 22, 23, 24});  // len=24
  const auto t2 = RunGpuTurn(eng, sess, 2, r2, {imgA});
  CHECK(t2.opened_cached == 16 && t2.done_cached == 16 && t2.images_encoded == 0);
  AssertGpuParity(t2, run_cold(r2, {imgA}), "turn2_hit_past_imgA");

  if (slot_checkpoints) {
    OpenRequest r2_retry = r2;
    r2_retry.temperature = 0.8;
    r2_retry.top_k = 4;
    r2_retry.seed = 12345u;
    const auto t2_retry = RunGpuTurn(eng, sess, 3, r2_retry, {imgA});
    CHECK(t2_retry.opened_cached == 24 && t2_retry.done_cached == 24 && t2_retry.images_encoded == 0);
    AssertGpuParity(t2_retry, run_cold(r2_retry, {imgA}), "turn2_exact_end_retry");
  }

  // 2. Digest collision invalidation (same geometry/offset/token_count, different pixels).
  const auto t3 = RunGpuTurn(eng, sess, 4, r2, {imgB});
  CHECK(t3.opened_cached == 0 && t3.done_cached == 0 && t3.images_encoded == 1);
  AssertGpuParity(t3, run_cold(r2, {imgB}), "turn3_imgB_no_false_hit");
  CHECK(t3.prefill_logits != t2.prefill_logits);

  // Plain-text prompt with raw image_token_id never false-hits cached image entry.
  const auto t_plain = RunGpuTurn(eng, sess, 5, r2, {});
  CHECK(t_plain.opened_cached == 0 && t_plain.images_encoded == 0);
  AssertGpuParity(t_plain, run_cold(r2, {}), "plain_text_no_false_hit");

  // 3. Multi-image incremental turn: Turn 1 has imgA; Turn 2 adds imgC -> ViT runs ONLY on imgC!
  OpenRequest rm1 = r1;
  rm1.tenant[0] = 0x55;
  const auto m1 = RunGpuTurn(eng, sess, 6, rm1, {imgA});
  CHECK(m1.opened_cached == 0 && m1.images_encoded == 1);

  OpenRequest rm2 = rm1;
  rm2.ids = {5, 6, kImgTok, kImgTok, kImgTok, kImgTok, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
             17, 18, kImgTok, kImgTok, 21, 22, 23, 24, 25, 26};  // imgC at [18, 20), len=26
  const auto m2 = RunGpuTurn(eng, sess, 7, rm2, {imgA, imgC});
  CHECK(m2.opened_cached == 16 && m2.done_cached == 16 && m2.images_encoded == 1);
  AssertGpuParity(m2, run_cold(rm2, {imgA, imgC}), "multi_img_partial_encode");

  OpenRequest rm3 = rm2;
  rm3.ids.insert(rm3.ids.end(), {27, 28, 29, 30});  // len=30 -> hits 24 past BOTH images!
  const auto m3 = RunGpuTurn(eng, sess, 8, rm3, {imgA, imgC});
  CHECK(m3.opened_cached == 24 && m3.done_cached == 24 && m3.images_encoded == 0);
  AssertGpuParity(m3, run_cold(rm3, {imgA, imgC}), "multi_img_hit_past_both");

  // 4. Mid-image boundary clamping + bypass + tenant + MTP spec=2.
  OpenRequest rb1;
  rb1.tenant[0] = 0x77;
  rb1.ids = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, kImgTok, kImgTok, kImgTok, kImgTok,
             kImgTok, kImgTok, kImgTok, kImgTok, 15, 16};  // len=22, imgW at [12, 20)
  rb1.max_tokens = 3;
  rb1.spec = 2;
  rb1.default_stop = false;
  const auto b1 = RunGpuTurn(eng, sess, 9, rb1, {imgW});
  CHECK(b1.opened_cached == 0 && b1.images_encoded == 1);
  AssertGpuParity(b1, run_cold(rb1, {imgW}), "mid_img_turn1");

  OpenRequest rb2 = rb1;
  rb2.ids.insert(rb2.ids.end(), {17, 18, 19, 20, 21, 22});  // len=28 -> must hit 8 (never 16!), save 24!
  const auto b2 = RunGpuTurn(eng, sess, 10, rb2, {imgW});
  CHECK(b2.opened_cached == 8 && b2.done_cached == 8 && b2.images_encoded == 1);
  AssertGpuParity(b2, run_cold(rb2, {imgW}), "mid_img_turn2_clamped_8");

  OpenRequest rb3 = rb2;
  rb3.ids.insert(rb3.ids.end(), {23, 24, 25, 26});  // len=32 -> hits 24 (past imgW!), 0 images encoded!
  const auto b3 = RunGpuTurn(eng, sess, 11, rb3, {imgW});
  CHECK(b3.opened_cached == 24 && b3.done_cached == 24 && b3.images_encoded == 0);
  AssertGpuParity(b3, run_cold(rb3, {imgW}), "mid_img_turn3_past_24");

  OpenRequest rb_byp = rb3;
  rb_byp.cache_control = "bypass";
  const auto bb = RunGpuTurn(eng, sess, 12, rb_byp, {imgW});
  CHECK(bb.opened_cached == 0 && bb.images_encoded == 1);
  AssertGpuParity(bb, run_cold(rb_byp, {imgW}), "bypass_imgW");

  OpenRequest rb_other = rb3;
  rb_other.tenant[0] = 0x88;
  const auto bo = RunGpuTurn(eng, sess, 13, rb_other, {imgW});
  CHECK(bo.opened_cached == 0 && bo.images_encoded == 1);
  AssertGpuParity(bo, run_cold(rb_other, {imgW}), "tenant_isolation");

  std::printf("[PASS] GPU Glm5NextGpuSession suite (slot_checkpoints=%d exact=%d)\n",
              slot_checkpoints ? 1 : 0, crucible::NumericsExact() ? 1 : 0);
}

void RunServeTelemetrySmoke(const fs::path& ckpt_dir, const fs::path& tmp) {
  const auto imgA = WriteImage(tmp, "srv_imgA.rgb", 2, 16, 16, 9001u);
  const auto imgB = WriteImage(tmp, "srv_imgB.rgb", 2, 16, 16, 9002u);
  auto img_json = [](const Glm5NextImageInput& im) {
    return std::string(R"([{"offset":)") + std::to_string(im.offset) + R"(,"height":)" + std::to_string(im.height) +
           R"(,"width":)" + std::to_string(im.width) + R"(,"digest":")" + im.digest + R"(","path":")" + im.path +
           R"("}])";
  };

  std::vector<std::string> lines;
  ServeConfig sc{ckpt_dir.string(),
                 {"--ctx", "64", "--streams", "1", "--prefill", "8", "--vision", "1",
                  "--conversation-cache-mib", "32", "--host-reserve-mib", "1024", "--cache-probation", "0"}};
  auto srv = StartServeBackend(sc, [&](std::string_view l) { lines.emplace_back(l); });

  // Turn 1 caches at 16; Turn 2 hits 16 on OPENED and DONE; Turn 3 swaps imgB and gets cached_tokens:0.
  srv->Command(
      R"({"op":"open","request_id":1,"request":{"ids":[5,6,125,125,125,125,7,8,9,10,11,12,13,14,15,16,17,18],"max_tokens":1,"stop_ids":[],"images":)" +
      img_json(imgA) + "}}");
  srv->Command(R"({"op":"prefill","request_id":1})");

  const size_t b2 = lines.size();
  srv->Command(
      R"({"op":"open","request_id":2,"request":{"ids":[5,6,125,125,125,125,7,8,9,10,11,12,13,14,15,16,17,18,19,20],"max_tokens":1,"stop_ids":[],"images":)" +
      img_json(imgA) + "}}");
  srv->Command(R"({"op":"prefill","request_id":2})");
  bool saw_open_16 = false, saw_done_16 = false;
  for (size_t i = b2; i < lines.size(); ++i) {
    if (lines[i].find(R"("event":"opened")") != std::string::npos &&
        lines[i].find(R"("cached_tokens":16)") != std::string::npos) {
      saw_open_16 = true;
    }
    if (lines[i].find(R"("event":"done")") != std::string::npos &&
        lines[i].find(R"("cache_hit":true,"cached_tokens":16,"prefill_tokens":4)") != std::string::npos) {
      saw_done_16 = true;
    }
  }
  CHECK(saw_open_16 && saw_done_16);

  const size_t b3 = lines.size();
  srv->Command(
      R"({"op":"open","request_id":3,"request":{"ids":[5,6,125,125,125,125,7,8,9,10,11,12,13,14,15,16,17,18,19,20],"max_tokens":1,"stop_ids":[],"images":)" +
      img_json(imgB) + "}}");
  srv->Command(R"({"op":"prefill","request_id":3})");
  bool saw_open_0 = false;
  for (size_t i = b3; i < lines.size(); ++i) {
    if (lines[i].find(R"("event":"opened")") != std::string::npos &&
        lines[i].find(R"("cached_tokens":0)") != std::string::npos) {
      saw_open_0 = true;
    }
  }
  CHECK(saw_open_0);

  srv->Command(R"({"op":"shutdown"})");
  CHECK(srv->Finish() == 0);
  std::printf("[PASS] GPU Glm5NextHostServe batch-v1 multimodal cache telemetry\n");
}

}  // namespace

int main() {
  try {
    int dev_count = 0;
    const hipError_t err = hipGetDeviceCount(&dev_count);
    if (err != hipSuccess || dev_count <= 0) {
      std::fprintf(stderr, "test_glm5next_vision_cache_gpu: no HIP GPU visible (%s)\n", hipGetErrorString(err));
      return 2;
    }

    ScopedDir tmp(fs::temp_directory_path() / ("crucible_glm5next_vis_cache_gpu_" + std::to_string(::getpid())));
    const fs::path ckpt_dir = tmp.path / "ckpt";
    WriteSyntheticExl3Checkpoint(ckpt_dir);

    LoadConfig lc;
    lc.checkpoint = ckpt_dir.string();
    lc.context = 64;
    lc.prefill_rows = 8;
    lc.mtp_window = 16;
    auto eng = LoadEngineBackend(lc);

    RunSessionSuite(*eng, tmp.path, /*slot_checkpoints=*/false);
    RunSessionSuite(*eng, tmp.path, /*slot_checkpoints=*/true);
    RunServeTelemetrySmoke(ckpt_dir, tmp.path);

    if (g_failures != 0) {
      std::fprintf(stderr, "test_glm5next_vision_cache_gpu: %d failures\n", g_failures);
      return 1;
    }
    std::printf("ALL test_glm5next_vision_cache_gpu PASSED\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_glm5next_vision_cache_gpu FAILED: %s\n", e.what());
    return 1;
  }
}
