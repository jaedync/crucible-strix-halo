// End-to-end synthetic EXL3 mul1 multimodal checkpoint verification for GLM-5.3-Flash (libcrucible_glm5next.so):
//   1. Writes a real 128-aligned EXL3 mul1 checkpoint on disk (K=2.5 & K=3.5 half-integer routed experts,
//      K=4 attention/dense/shared/MTP/split-vision, K=6 lm_head, real [index_head_dim, hidden_size] compress gate,
//      and channel-major [O, C, 2, 2] vision downsample).
//   2. Verifies GPU forward == pure-host CPU reference (HostExl3Mul1MatVec + cpu_ref.h + vision_ref.h) for:
//      - Vision tower encoding (glm5_next_vision)
//      - Multimodal text prefill (image_token_id splice) + decode logits
//      - 1-layer MTP draft proposal + KDA rollback exactness
//   3. Verifies live dlopen("libcrucible_glm5next.so") batch-v1 token streaming (ready -> open with image ->
//      prefill -> verify_step -> step -> done -> ping -> shutdown).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../../engine/gfx1151/runtime_memory_policy.h"
#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/model/glm5next/config.h"
#include "../../engine/model/glm5next/cpu_ref.h"
#include "../../engine/model/glm5next/gpu_model.h"
#include "../../engine/model/glm5next/pack_reader.h"
#include "../../engine/ffi/glm5next_reserved_frontiers.h"
#include "../../engine/model/glm5next/vision_ref.h"
#include "../../engine/runtime/sha256.h"

#include <dlfcn.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::glm5next;

static int g_failures = 0;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

namespace {

uint16_t F32ToBf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

uint16_t F32ToF16(float x) {
  const __half h = __float2half(x);
  uint16_t u = 0;
  std::memcpy(&u, &h, 2);
  return u;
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
    // Review P2A-C1: real EXL3 mul1 marker is scalar I32 [] with value kExl3Mul1Marker (0x83DCD12Du).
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

    // Review P2A-C1: write real model.safetensors.index.json mapping every tensor to model.safetensors.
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

std::string WriteSyntheticExl3Checkpoint(const fs::path& dir, bool dense_f16_wq_b = false, int kv_rank = 128) {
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
      "kv_lora_rank": )" + std::to_string(kv_rank) + R"(,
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
  uint64_t seed = 100;
  auto vec = [&](size_t n, float scale, float bias = 0.0f) {
    std::vector<float> v(n);
    ++seed;
    for (size_t i = 0; i < n; ++i) v[i] = bias + DeterministicVal(seed, i, scale);
    return v;
  };

  // Embeddings, final norm, and 6-bit EXL3 lm_head.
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
    w.AddExl3Linear(ap + "kv_a_proj_with_mqa", 128, kv_rank, 4, ++seed);
    w.AddF32(ap + "kv_a_layernorm.weight", {kv_rank}, vec(kv_rank, 0.05f, 1.0f));
    w.AddBf16(ap + "kv_b_proj.weight", {256, kv_rank}, vec(256 * kv_rank, 0.05f));
    w.AddExl3Linear(ap + "o_proj", 128, 128, 4, ++seed);
    if (dense_f16_wq_b) {
      w.AddF16(ap + "indexer.wq_b.weight", {128, 128}, vec(128 * 128, 0.05f));
    } else {
      w.AddExl3Linear(ap + "indexer.wq_b", 128, 128, 4, ++seed);
    }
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
    // Expert 0 uses half-integer K=2.5 (40 words), Expert 1 uses K=3.5 (56 words), Expert 2 uses integer K=4!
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

  // Layer 0: KDA + Dense MLP.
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

  // Layer 1: MLA + DSA + MoE (K2.5 & K3.5 experts).
  {
    const std::string lp = LayerPrefix(1);
    add_mhc(lp);
    w.AddF32(lp + "input_layernorm.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddF32(lp + "post_attention_layernorm.weight", {128}, vec(128, 0.05f, 1.0f));
    add_mla(lp);
    add_moe(lp);
  }

  // Layer 2: MTP Layer (eh_proj + MLA/DSA + MoE + shared_head.norm).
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

  // Vision tower (split EXL3 q/k/v_proj + biases + channel-major downsample + merger).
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
    w.AddBf16("model.visual.downsample.weight", {128, 128, 2, 2}, vec(128 * 128 * 4, 0.03f));
    w.AddF32("model.visual.downsample.bias", {128}, vec(128, 0.02f));
    w.AddExl3Linear("model.visual.merger.proj", 128, 128, 4, ++seed, true);
    w.AddF32("model.visual.merger.post_projection_norm.weight", {128}, vec(128, 0.05f, 1.0f));
    w.AddF32("model.visual.merger.post_projection_norm.bias", {128}, vec(128, 0.02f));
    w.AddExl3Linear("model.visual.merger.gate_proj", 128, 128, 4, ++seed, true);
    w.AddExl3Linear("model.visual.merger.up_proj", 128, 128, 4, ++seed, true);
    w.AddExl3Linear("model.visual.merger.down_proj", 128, 128, 4, ++seed, true);
  }

  w.WriteTo(dir);
  return cfg_json;
}

struct DraftObservation {
  std::vector<int> ids;
  std::vector<float> logits;
  std::vector<int> tokens;
  std::vector<float> probs;
};

// Keep history scores tied at zero. Only the unused rows of the trunk index change between runs.
DraftObservation ObserveDraft(const Glm5NextDeviceWeights& dw, Glm5NextDeviceWorkspace& ws,
                              Glm5NextDeviceState& state, Glm5NextDeviceState* peer, int depth, int seed) {
  const auto& g = dw.cfg.geom;
  const int pool = g.index_kpool, first = state.pos / pool;
  std::vector<uint16_t> row(g.index_head_dim);
  for (int block = first; block * pool < state.pos + depth; ++block) {
    for (int d = 0; d < g.index_head_dim; ++d) {
      row[d] = F32ToBf16((seed & 1 ? -1.f : 1.f) * (1.f + DeterministicVal(seed / 2 + block, d, 4.f)));
    }
    HIP_OK(hipMemcpy(state.ResolveMlaKpoolBlockPtr(state.last_mla_layer, block), row.data(),
                     row.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
  }
  // A score can change even if a negative projection keeps the row out of the winning set.
  constexpr float guard = 12345.0f;
  HIP_OK(hipMemcpy(ws.dsa_block_scores + first, &guard, sizeof(float), hipMemcpyHostToDevice));
  state.mtp_warmed_pos = state.pos - 1;
  DraftObservation out;
  if (peer) {
    peer->mtp_warmed_pos = peer->pos - 1;
    auto draft = Glm5NextProposeMtpDraftBatchChainWithProbsGpu(dw, {peer, &state}, {13, 31}, depth, ws);
    out.tokens = draft.tokens.back();
    out.probs = draft.probs.back();
  } else {
    auto draft = Glm5NextProposeMtpDraftChainWithProbsGpu(dw, state, 31, depth, ws);
    out.tokens = draft.tokens;
    out.probs = draft.probs;
  }
  float score;
  HIP_OK(hipMemcpy(&score, ws.dsa_block_scores + first, sizeof(float), hipMemcpyDeviceToHost));
  CHECK(score == guard);
  const int room = g.index_topk + g.index_kpool - state.pos % g.index_kpool;
  CHECK(int(out.tokens.size()) == std::min(depth, room));
  const bool batch_rows = peer && g.kv_lora_rank == 512;
  int count;
  HIP_OK(hipMemcpy(&count, batch_rows ? ws.dsa_n_sel_batch + 1 : ws.dsa_n_sel, sizeof(int), hipMemcpyDeviceToHost));
  if (count < 0 || count > ws.dsa_sel_stride) throw std::runtime_error("invalid MTP selection count");
  out.ids.resize(count);
  const int* ids = batch_rows ? ws.dsa_sel_indices_batch + ws.dsa_sel_stride : ws.dsa_sel_indices;
  HIP_OK(hipMemcpy(out.ids.data(), ids, count * sizeof(int), hipMemcpyDeviceToHost));
  out.logits.resize(g.vocab_size * (peer ? 2 : 1));
  HIP_OK(hipMemcpy(out.logits.data(), ws.logits, out.logits.size() * sizeof(float), hipMemcpyDeviceToHost));
  return out;
}

void CheckDraftIsolation(const Glm5NextDeviceWeights& dw, Glm5NextDeviceWorkspace& ws,
                         Glm5NextDeviceState& state, Glm5NextDeviceState* peer, int depth) {
  const auto& g = dw.cfg.geom;
  const int start = state.pos - state.pos % g.index_kpool;
  const int end = std::min(state.pos + depth - 1, start + g.index_topk + g.index_kpool - 1);
  // Partial pools are outside the history budget, including at 2049 keys.
  const int history = g.index_topk - (end - start) / g.index_kpool * g.index_kpool;
  std::vector<int> expected(history + end - start);
  std::iota(expected.begin(), expected.begin() + history, 0);
  std::iota(expected.begin() + history, expected.end(), start);
  const auto ref = ObserveDraft(dw, ws, state, peer, depth, 0);
  CHECK(ref.ids == expected);
  CHECK(std::all_of(ref.logits.begin(), ref.logits.end(), [](float x) { return std::isfinite(x); }));
  int changed_ids = 0, changed_logits = 0;
  for (int seed : {1, 2, 3}) {
    const auto got = ObserveDraft(dw, ws, state, peer, depth, seed);
    changed_ids += got.ids != ref.ids;
    changed_logits += std::memcmp(got.logits.data(), ref.logits.data(), ref.logits.size() * sizeof(float)) != 0;
    CHECK(got.tokens == ref.tokens);
    CHECK(got.probs.size() == ref.probs.size() &&
          !std::memcmp(got.probs.data(), ref.probs.data(), ref.probs.size() * sizeof(float)));
  }
  std::printf("MTP rank=%d paged=%d batch=%d pos=%d depth=%d changed_ids=%d changed_logits=%d\n",
              g.kv_lora_rank, int(state.IsPaged()), peer ? 2 : 1, state.pos, depth, changed_ids, changed_logits);
  CHECK(changed_ids == 0 && changed_logits == 0);
}

void CheckSharedMtpIndex(const fs::path& dir, int rank) {
  constexpr int ctx = 2112;
  WriteSyntheticExl3Checkpoint(dir, false, rank);
  auto cfg = LoadGlm5NextConfig(dir.string());
  cfg.geom.max_position_embeddings = ctx;
  {
    const auto tiny = LoadGlm5NextGpuWeightsFromCheckpoint(dir.string(), cfg);
    Glm5NextDeviceWorkspace ws(cfg, 16, ctx, tiny.max_kda_rank, 2);
    Glm5NextDeviceState state(cfg, ctx), peer(cfg, ctx);
    state.pos = 19;
    peer.pos = 4;
    for (int depth : {1, 7}) {
      CheckDraftIsolation(tiny, ws, state, nullptr, depth);
      CheckDraftIsolation(tiny, ws, state, &peer, depth);
    }
  }
  cfg.geom.index_topk = 2048;
  const auto dw = LoadGlm5NextGpuWeightsFromCheckpoint(dir.string(), cfg);
  Glm5NextDeviceWorkspace ws(cfg, 16, ctx, dw.max_kda_rank, 2);
  Glm5NextDeviceState peer(cfg, ctx);
  peer.pos = 37;  // A dense first slot must not set the second slot's index boundary.
  for (int pos : {2048, 2049, 2050, 2051, 2052}) {
    Glm5NextUnifiedKvSlab slab(cfg, 33, 1, 1);
    if (!slab.TryAllocateSegment(0)) throw std::runtime_error("KV segment allocation failed");
    Glm5NextDeviceState flat(cfg, ctx), paged(cfg, ctx, &slab, 0);
    // The next pool at 2048 is in the overflow page. At 2052 it is in a regular, permuted page.
    std::vector<int32_t> pages((pos + 63) / 64);
    std::iota(pages.rbegin(), pages.rend(), 0);
    paged.BindPages(pages);
    for (auto* state : {&flat, &paged}) {
      state->pos = pos;
      for (int depth : {2, 5, 7}) {
        CheckDraftIsolation(dw, ws, *state, nullptr, depth);
        CheckDraftIsolation(dw, ws, *state, &peer, depth);
      }
    }
  }

  // Two sparse slots must use their own query rows and trunk lengths. A dense peer cannot detect a row swap.
  Glm5NextDeviceState other(cfg, ctx);
  peer.pos = 2051;
  other.pos = 2101;
  for (auto* state : {&peer, &other}) {
    const auto& g = cfg.geom;
    std::vector<uint16_t> keys(size_t(state->pos / g.index_kpool) * g.index_head_dim);
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = F32ToBf16(DeterministicVal(state->pos, i, 1.f));
    HIP_OK(hipMemcpy(state->ResolveMlaKpoolBlockPtr(state->last_mla_layer, 0), keys.data(),
                     keys.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
  }
  const auto single = ObserveDraft(dw, ws, other, nullptr, 7, 0);
  const auto batch = ObserveDraft(dw, ws, other, &peer, 7, 1);
  CHECK(single.ids == batch.ids);
  CHECK(single.tokens == batch.tokens);
  // ObserveDraft puts the peer first and the slot under test second.
  CHECK(std::memcmp(single.logits.data(), batch.logits.data() + cfg.geom.vocab_size,
                    single.logits.size() * sizeof(float)) == 0);
}


// Verify batched C=2..8 HIP graph capture/replay (multi-step pos replay, dense->sparse transition, mixed dense+sparse,
// warm_mask/head_screen_hint key transitions) and B=9 non-graph fallback with dense slots 0..7 + sparse slot 8.
void CheckBatchedGraphAndSparseB9(const fs::path& dir) {
  constexpr int ctx = 64;
  WriteSyntheticExl3Checkpoint(dir, false, /*kv_rank=*/512);
  const auto cfg = LoadGlm5NextConfig(dir.string());
  const auto dw = LoadGlm5NextGpuWeightsFromCheckpoint(dir.string(), cfg);
  Glm5NextDeviceWorkspace ws(cfg, 32, ctx, dw.max_kda_rank, 16);
  auto count_graphs = [&]() {
    int n = 0;
    for (int i = 0; i < Glm5NextDeviceWorkspace::kMaxBatchedDecodeGraphs; ++i) {
      if (ws.batched_decode_graphs[i].exec != nullptr) ++n;
    }
    return n;
  };
  auto check_close = [](const std::vector<float>& got, int slot, const std::vector<float>& ref, int vocab,
                        const char* label) {
    float mx = 0.0f;
    for (int i = 0; i < vocab; ++i) {
      const float g_val = got[static_cast<size_t>(slot) * static_cast<size_t>(vocab) + static_cast<size_t>(i)];
      if (!std::isfinite(g_val)) {
        std::fprintf(stderr, "FAIL %s slot=%d non-finite logit[%d]=%g\n", label, slot, i, g_val);
        ++g_failures;
        return;
      }
      mx = std::max(mx, std::fabs(g_val - ref[static_cast<size_t>(i)]));
    }
    if (mx >= 1e-4f) {
      std::fprintf(stderr, "FAIL %s slot=%d max_abs_diff=%.6f\n", label, slot, mx);
      ++g_failures;
    }
  };
  const int V = cfg.geom.vocab_size;
  CHECK(cfg.geom.kv_lora_rank == 512 && cfg.geom.index_topk == 4 && cfg.geom.index_kpool == 4);

  // (a) Multi-step pos replay, dense->sparse transition, mixed dense+sparse, warm_mask & head_screen_hint keys.
  Glm5NextDeviceState s0g(cfg, ctx), s1g(cfg, ctx), s0r(cfg, ctx), s1r(cfg, ctx);
  (void)Glm5NextForwardTokensGpu(dw, {3, 7}, nullptr, nullptr, s0g, ws, true, true);
  (void)Glm5NextForwardTokensGpu(dw, {3, 7}, nullptr, nullptr, s0r, ws, true, true);
  (void)Glm5NextForwardTokensGpu(dw, {5, 11, 13}, nullptr, nullptr, s1g, ws, true, true);
  (void)Glm5NextForwardTokensGpu(dw, {5, 11, 13}, nullptr, nullptr, s1r, ws, true, true);

  // Step 1: pos={2, 3} -> both dense (sl=3,4 <= 4), captures graph #1.
  {
    const auto bg = Glm5NextForwardBatchedDecodeGpu(dw, {&s0g, &s1g}, {17, 19}, ws, true);
    const auto r0 = Glm5NextForwardTokensGpu(dw, {17}, nullptr, nullptr, s0r, ws, true, true);
    const auto r1 = Glm5NextForwardTokensGpu(dw, {19}, nullptr, nullptr, s1r, ws, true, true);
    CHECK(count_graphs() == 1);
    check_close(bg, 0, r0, V, "batched_graph_step1_dense");
    check_close(bg, 1, r1, V, "batched_graph_step1_dense");
  }
  // Step 2: pos={3, 4} -> mixed dense (sl=4) + sparse (sl=5), transitions slot 1 dense->sparse, captures graph #2.
  {
    const auto bg = Glm5NextForwardBatchedDecodeGpu(dw, {&s0g, &s1g}, {23, 29}, ws, true);
    const auto r0 = Glm5NextForwardTokensGpu(dw, {23}, nullptr, nullptr, s0r, ws, true, true);
    const auto r1 = Glm5NextForwardTokensGpu(dw, {29}, nullptr, nullptr, s1r, ws, true, true);
    CHECK(count_graphs() == 2);
    check_close(bg, 0, r0, V, "batched_graph_step2_mixed");
    check_close(bg, 1, r1, V, "batched_graph_step2_mixed");
  }
  // Step 3: pos={4, 5} -> both sparse, captures graph #3.
  {
    const auto bg = Glm5NextForwardBatchedDecodeGpu(dw, {&s0g, &s1g}, {31, 37}, ws, true);
    const auto r0 = Glm5NextForwardTokensGpu(dw, {31}, nullptr, nullptr, s0r, ws, true, true);
    const auto r1 = Glm5NextForwardTokensGpu(dw, {37}, nullptr, nullptr, s1r, ws, true, true);
    CHECK(count_graphs() == 3);
    check_close(bg, 0, r0, V, "batched_graph_step3_sparse");
    check_close(bg, 1, r1, V, "batched_graph_step3_sparse");
  }
  // Step 4: pos={5, 6} -> both sparse, MUST replay graph #3 with zero new capture!
  {
    const auto bg = Glm5NextForwardBatchedDecodeGpu(dw, {&s0g, &s1g}, {41, 43}, ws, true);
    const auto r0 = Glm5NextForwardTokensGpu(dw, {41}, nullptr, nullptr, s0r, ws, true, true);
    const auto r1 = Glm5NextForwardTokensGpu(dw, {43}, nullptr, nullptr, s1r, ws, true, true);
    CHECK(count_graphs() == 3);
    check_close(bg, 0, r0, V, "batched_graph_step4_replay");
    check_close(bg, 1, r1, V, "batched_graph_step4_replay");
  }
  // Step 5: warm_mask transition {1, 0} -> new graph #4, slot 1 MTP untouched.
  {
    const int s1_mtp_before = s1g.mtp_warmed_pos;
    const std::vector<uint8_t> wm{1u, 0u};
    const auto bg = Glm5NextForwardBatchedDecodeGpu(dw, {&s0g, &s1g}, {47, 53}, ws, std::span<const uint8_t>(wm));
    const auto r0 = Glm5NextForwardTokensGpu(dw, {47}, nullptr, nullptr, s0r, ws, true, true);
    const auto r1 = Glm5NextForwardTokensGpu(dw, {53}, nullptr, nullptr, s1r, ws, true, false);
    CHECK(count_graphs() == 4);
    CHECK(s1g.mtp_warmed_pos == s1_mtp_before);
    check_close(bg, 0, r0, V, "batched_graph_step5_warm_mask");
    check_close(bg, 1, r1, V, "batched_graph_step5_warm_mask");
  }
  // Step 6: head_screen_hint transition 0 -> 1 -> new graph #5, exact parity.
  {
    ws.SetHeadScreenHint(crucible::HeadScreenHint::kGreedy);
    const auto bg = Glm5NextForwardBatchedDecodeGpu(dw, {&s0g, &s1g}, {59, 61}, ws, true);
    ws.SetHeadScreenHint(crucible::HeadScreenHint::kExact);
    const auto r0 = Glm5NextForwardTokensGpu(dw, {59}, nullptr, nullptr, s0r, ws, true, true);
    const auto r1 = Glm5NextForwardTokensGpu(dw, {61}, nullptr, nullptr, s1r, ws, true, true);
    CHECK(count_graphs() == 5);
    check_close(bg, 0, r0, V, "batched_graph_step6_head_hint");
    check_close(bg, 1, r1, V, "batched_graph_step6_head_hint");
  }

  // (b) B=9 regression: slots 0..7 dense (pos=1), slot 8 sparse (pos=24 -> 6 complete blocks vs index_topk=4).
  // Poison ws.dsa_q_idx and ws.dsa_weights with huge opposing signs so skipping indexer projection on B >= 9 selects
  // the wrong block on slot 8 (verified RED before fixing any_sparse_dec, GREEN after).
  {
    std::vector<std::unique_ptr<Glm5NextDeviceState>> b_st, r_st;
    std::vector<Glm5NextDeviceState*> b_ptrs;
    std::vector<int> step_toks(9);
    std::vector<int> sparse_pfx(24);
    for (int i = 0; i < 24; ++i) sparse_pfx[static_cast<size_t>(i)] = (i * 11 + 5) % V;
    for (int b = 0; b < 9; ++b) {
      b_st.push_back(std::make_unique<Glm5NextDeviceState>(cfg, ctx));
      r_st.push_back(std::make_unique<Glm5NextDeviceState>(cfg, ctx));
      b_ptrs.push_back(b_st.back().get());
      const std::vector<int> pfx = (b < 8) ? std::vector<int>{3 + b} : sparse_pfx;
      (void)Glm5NextForwardTokensGpu(dw, pfx, nullptr, nullptr, *b_st.back(), ws, true, false);
      (void)Glm5NextForwardTokensGpu(dw, pfx, nullptr, nullptr, *r_st.back(), ws, true, false);
      step_toks[static_cast<size_t>(b)] = 30 + b;
    }
    std::vector<float> bad_q(9u * static_cast<size_t>(cfg.geom.IndexerQWidth()), -500.0f);
    std::vector<float> bad_w(9u * static_cast<size_t>(cfg.geom.index_n_heads), -500.0f);
    HIP_OK(hipMemcpy(ws.dsa_q_idx, bad_q.data(), bad_q.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(ws.dsa_weights, bad_w.data(), bad_w.size() * sizeof(float), hipMemcpyHostToDevice));
    const auto bg9 = Glm5NextForwardBatchedDecodeGpu(dw, b_ptrs, step_toks, ws, false);
    for (int b = 0; b < 9; ++b) {
      const auto ref_b = Glm5NextForwardTokensGpu(dw, {step_toks[static_cast<size_t>(b)]}, nullptr, nullptr,
                                                  *r_st[static_cast<size_t>(b)], ws, true, false);
      check_close(bg9, b, ref_b, V, "batched_decode_b9_slot8_sparse");
    }
  }
  if (g_failures == 0) {
    std::printf("[glm5next] batched decode graph (replay/transition/keys) + B=9 sparse slot 8 parity OK\n");
  }
}

// Pure-host EXL3 linear helper matching GPU LaunchGlm5NextLinear (for exact CPU reference parity).
std::vector<float> HostExl3Linear(st::Checkpoint& ck, const std::string& prefix, int in_dim, int out_dim,
                                  bool allow_half, bool check_bias, const float* x_txi, int T) {
  std::vector<float> bias;
  if (check_bias && ck.Has(prefix + ".bias")) bias = LoadTensorF32(ck, prefix + ".bias", static_cast<size_t>(out_dim));
  std::vector<float> out(static_cast<size_t>(T) * static_cast<size_t>(out_dim));
  if (!ck.Has(prefix + ".trellis") && ck.Has(prefix + ".weight")) {
    const auto w = LoadTensorF32(ck, prefix + ".weight", static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim));
    for (int t = 0; t < T; ++t) {
      MatVecBias(w.data(), bias.empty() ? nullptr : bias.data(), x_txi + static_cast<size_t>(t) * in_dim, out_dim,
                 in_dim, out.data() + static_cast<size_t>(t) * out_dim);
    }
    return out;
  }
  const st::TensorInfo tr = ck.Info(prefix + ".trellis");
  const int k = detail::Glm5NextTrellisK(tr.shape[2], allow_half);
  const size_t n_tiles = static_cast<size_t>(in_dim / 16) * static_cast<size_t>(out_dim / 16);
  std::vector<uint32_t> repacked(n_tiles * static_cast<size_t>(crucible::TileDwords(k)));
  RepackExl3TrellisToCrucible(ck.Data(prefix + ".trellis"), in_dim, out_dim, k, repacked.data());
  const auto* suh = reinterpret_cast<const uint16_t*>(ck.Data(prefix + ".suh"));
  const auto* svh = reinterpret_cast<const uint16_t*>(ck.Data(prefix + ".svh"));
  for (int t = 0; t < T; ++t) {
    HostExl3Mul1MatVec(repacked.data(), suh, svh, bias.empty() ? nullptr : bias.data(),
                       x_txi + static_cast<size_t>(t) * in_dim, in_dim, out_dim, k,
                       out.data() + static_cast<size_t>(t) * out_dim);
  }
  return out;
}

void ClampedSwiGluVec(const float* g, const float* u, size_t n, float lim, float* out) {
  for (size_t i = 0; i < n; ++i) out[i] = ClampedSwiGlu(g[i], u[i], lim);
}

std::vector<float> HostVisionForward(st::Checkpoint& ck, const Glm5NextConfig& cfg, const std::vector<float>& cthw,
                                     int grid_h, int grid_w) {
  const auto& v = cfg.vision;
  const int N = grid_h * grid_w;
  const int H = v.hidden_size;
  const int I = v.intermediate_size;
  const int D = v.out_hidden_size;
  const int Pi = v.projection_intermediate_size;
  const int n_merged = (grid_h / v.spatial_merge_size) * (grid_w / v.spatial_merge_size);

  const auto pe_w = LoadTensorF32(ck, "model.visual.patch_embed.proj.weight",
                                  static_cast<size_t>(H * v.in_channels * v.temporal_patch_size * v.patch_size * v.patch_size));
  const auto pe_b = LoadTensorF32(ck, "model.visual.patch_embed.proj.bias", static_cast<size_t>(H));
  std::vector<float> x = VisionPatchEmbed3D(v, cthw.data(), grid_h, grid_w, pe_w.data(), pe_b.data());

  for (int b = 0; b < v.depth; ++b) {
    const std::string bp = VisionBlockPrefix(b);
    const auto n1 = LoadTensorF32(ck, bp + "norm1.weight", static_cast<size_t>(H));
    const auto n2 = LoadTensorF32(ck, bp + "norm2.weight", static_cast<size_t>(H));
    const auto qn = LoadTensorF32(ck, bp + "attn.q_norm.weight", static_cast<size_t>(v.HeadDim()));
    const auto kn = LoadTensorF32(ck, bp + "attn.k_norm.weight", static_cast<size_t>(v.HeadDim()));

    std::vector<float> xn(static_cast<size_t>(N * H));
    for (int t = 0; t < N; ++t) RmsNorm(x.data() + t * H, n1.data(), H, v.rms_norm_eps, xn.data() + t * H);
    const auto q = HostExl3Linear(ck, bp + "attn.q_proj", H, H, false, true, xn.data(), N);
    const auto k = HostExl3Linear(ck, bp + "attn.k_proj", H, H, false, true, xn.data(), N);
    const auto vv = HostExl3Linear(ck, bp + "attn.v_proj", H, H, false, true, xn.data(), N);
    std::vector<float> qn_b = q, kn_b = k;
    for (int p = 0; p < N; ++p) {
      const int row = p / grid_w, col = p % grid_w;
      for (int h = 0; h < v.num_heads; ++h) {
        float* qh = qn_b.data() + (p * v.num_heads + h) * v.HeadDim();
        float* kh = kn_b.data() + (p * v.num_heads + h) * v.HeadDim();
        RmsNorm(qh, qn.data(), v.HeadDim(), v.rms_norm_eps, qh);
        RmsNorm(kh, kn.data(), v.HeadDim(), v.rms_norm_eps, kh);
        ApplyVision2DRope(qh, v.HeadDim(), row, col, 10000.0f);
        ApplyVision2DRope(kh, v.HeadDim(), row, col, 10000.0f);
      }
    }
    std::vector<float> attn(static_cast<size_t>(N * H));
    const float sc = 1.0f / std::sqrt(static_cast<float>(v.HeadDim()));
    for (int h = 0; h < v.num_heads; ++h) {
      for (int i = 0; i < N; ++i) {
        std::vector<double> scores(static_cast<size_t>(N));
        double mx = -1e300;
        for (int j = 0; j < N; ++j) {
          double dot = 0.0;
          for (int d = 0; d < v.HeadDim(); ++d) {
            dot += double(qn_b[(i * v.num_heads + h) * v.HeadDim() + d]) *
                   double(kn_b[(j * v.num_heads + h) * v.HeadDim() + d]);
          }
          scores[static_cast<size_t>(j)] = dot * sc;
          mx = std::max(mx, scores[static_cast<size_t>(j)]);
        }
        double denom = 0.0;
        for (double& s : scores) { s = std::exp(s - mx); denom += s; }
        for (int d = 0; d < v.HeadDim(); ++d) {
          double acc = 0.0;
          for (int j = 0; j < N; ++j) acc += (scores[static_cast<size_t>(j)] / denom) * double(vv[(j * v.num_heads + h) * v.HeadDim() + d]);
          attn[(i * v.num_heads + h) * v.HeadDim() + d] = static_cast<float>(acc);
        }
      }
    }
    const auto proj = HostExl3Linear(ck, bp + "attn.proj", H, H, false, true, attn.data(), N);
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

    for (int t = 0; t < N; ++t) RmsNorm(x.data() + t * H, n2.data(), H, v.rms_norm_eps, xn.data() + t * H);
    const auto mg = HostExl3Linear(ck, bp + "mlp.gate_proj", H, I, false, true, xn.data(), N);
    const auto mu = HostExl3Linear(ck, bp + "mlp.up_proj", H, I, false, true, xn.data(), N);
    std::vector<float> mid(static_cast<size_t>(N * I));
    ClampedSwiGluVec(mg.data(), mu.data(), mid.size(), v.swiglu_limit, mid.data());
    const auto md = HostExl3Linear(ck, bp + "mlp.down_proj", I, H, false, true, mid.data(), N);
    for (size_t i = 0; i < x.size(); ++i) x[i] += md[i];
  }

  const auto post_n = LoadTensorF32(ck, "model.visual.post_layernorm.weight", static_cast<size_t>(H));
  std::vector<float> normed(static_cast<size_t>(N * H));
  for (int t = 0; t < N; ++t) RmsNorm(x.data() + t * H, post_n.data(), H, v.rms_norm_eps, normed.data() + t * H);

  const int mw = v.MergedWidth();
  std::vector<float> merged(static_cast<size_t>(n_merged * mw));
  int idx = 0;
  for (int br = 0; br < grid_h; br += v.spatial_merge_size) {
    for (int bc = 0; bc < grid_w; bc += v.spatial_merge_size) {
      float* dst = merged.data() + static_cast<size_t>(idx++) * mw;
      for (int d = 0; d < H; ++d) {
        int s = 0;
        for (int dr = 0; dr < v.spatial_merge_size; ++dr) {
          for (int dc = 0; dc < v.spatial_merge_size; ++dc) {
            dst[d * (v.spatial_merge_size * v.spatial_merge_size) + s++] = normed[((br + dr) * grid_w + (bc + dc)) * H + d];
          }
        }
      }
    }
  }
  const auto ds_w = LoadTensorF32(ck, "model.visual.downsample.weight", static_cast<size_t>(D * mw));
  const auto ds_b = LoadTensorF32(ck, "model.visual.downsample.bias", static_cast<size_t>(D));
  std::vector<float> ds(static_cast<size_t>(n_merged * D));
  for (int m = 0; m < n_merged; ++m) MatVecBias(ds_w.data(), ds_b.data(), merged.data() + m * mw, D, mw, ds.data() + m * D);
  const auto mp = HostExl3Linear(ck, "model.visual.merger.proj", D, D, false, true, ds.data(), n_merged);
  const auto pn_w = LoadTensorF32(ck, "model.visual.merger.post_projection_norm.weight", static_cast<size_t>(D));
  const auto pn_b = LoadTensorF32(ck, "model.visual.merger.post_projection_norm.bias", static_cast<size_t>(D));
  std::vector<float> pn(static_cast<size_t>(n_merged * D));
  for (int m = 0; m < n_merged; ++m) {
    LayerNorm(mp.data() + m * D, pn_w.data(), pn_b.data(), D, v.rms_norm_eps, pn.data() + m * D);
    for (int i = 0; i < D; ++i) {
      const double xv = double(pn[m * D + i]);
      pn[m * D + i] = float(0.5 * xv * (1.0 + std::erf(xv * 0.70710678118654752440)));
    }
  }
  const auto mg = HostExl3Linear(ck, "model.visual.merger.gate_proj", D, Pi, false, true, pn.data(), n_merged);
  const auto mu = HostExl3Linear(ck, "model.visual.merger.up_proj", D, Pi, false, true, pn.data(), n_merged);
  std::vector<float> mid(static_cast<size_t>(n_merged * Pi));
  ClampedSwiGluVec(mg.data(), mu.data(), mid.size(), v.swiglu_limit, mid.data());
  return HostExl3Linear(ck, "model.visual.merger.down_proj", Pi, D, false, true, mid.data(), n_merged);
}

struct HostState {
  std::vector<float> kda_conv;
  std::vector<float> kda_s;
  std::vector<uint8_t> mla_fp8;
  std::vector<float> mla_sc;
  std::vector<float> idx_k;
  std::vector<float> idx_g;
  std::vector<uint8_t> mtp_mla_fp8;
  std::vector<float> mtp_mla_sc;
  std::vector<float> last_h;
  std::vector<std::vector<float>> all_h;
  int pos = 0;
};

// Pure-host warmed MTP Layer-45 step (updates mtp_mla KV at mtp_pos, shares trunk indexer when enabled).
std::vector<float> HostMtpStep(st::Checkpoint& ck, const Glm5NextConfig& cfg, const float* h_prev, int next_tok,
                               int mtp_pos, bool compute_logits, HostState& st) {
  const auto& g = cfg.geom;
  const int H = g.hidden_size, R = g.kv_lora_rank, nh = g.num_attention_heads;
  const int Dk = g.qk_nope_head_dim, Dv = g.v_head_dim, ih = g.index_n_heads, id = g.index_head_dim;
  const std::string lp = LayerPrefix(2);
  const auto emb = LoadTensorF32(ck, "model.language_model.embed_tokens.weight", static_cast<size_t>(g.vocab_size * H));
  const auto enorm = LoadTensorF32(ck, lp + "enorm.weight", static_cast<size_t>(H));
  const auto hnorm = LoadTensorF32(ck, lp + "hnorm.weight", static_cast<size_t>(H));

  std::vector<float> cat(2 * H);
  RmsNorm(emb.data() + static_cast<size_t>(next_tok) * H, enorm.data(), H, g.rms_norm_eps, cat.data());
  RmsNorm(h_prev, hnorm.data(), H, g.rms_norm_eps, cat.data() + H);
  std::vector<float> x = HostExl3Linear(ck, lp + "eh_proj", 2 * H, H, false, false, cat.data(), 1);

  const auto in_n = LoadTensorF32(ck, lp + "input_layernorm.weight", static_cast<size_t>(H));
  std::vector<float> sn(H);
  RmsNorm(x.data(), in_n.data(), H, g.rms_norm_eps, sn.data());

  const std::string ap = lp + "self_attn.";
  auto q_lo = HostExl3Linear(ck, ap + "q_a_proj", H, g.q_lora_rank, false, false, sn.data(), 1);
  const auto qan = LoadTensorF32(ck, ap + "q_a_layernorm.weight", static_cast<size_t>(g.q_lora_rank));
  RmsNorm(q_lo.data(), qan.data(), g.q_lora_rank, g.rms_norm_eps, q_lo.data());
  const auto q = HostExl3Linear(ck, ap + "q_b_proj", g.q_lora_rank, g.MlaQWidth(), false, false, q_lo.data(), 1);
  auto ckv = HostExl3Linear(ck, ap + "kv_a_proj_with_mqa", H, R, false, false, sn.data(), 1);
  const auto kvan = LoadTensorF32(ck, ap + "kv_a_layernorm.weight", static_cast<size_t>(R));
  RmsNorm(ckv.data(), kvan.data(), R, g.rms_norm_eps, ckv.data());
  QuantizeLatentKvFp8(ckv.data(), R, st.mtp_mla_fp8.data() + static_cast<size_t>(mtp_pos) * R,
                      &st.mtp_mla_sc[static_cast<size_t>(mtp_pos)]);

  const auto kvb = LoadTensorF32(ck, ap + "kv_b_proj.weight", static_cast<size_t>(nh * (Dk + Dv) * R));
  std::vector<float> uk(static_cast<size_t>(nh * Dk * R)), uv(static_cast<size_t>(nh * Dv * R));
  for (int h = 0; h < nh; ++h) {
    std::memcpy(uk.data() + h * Dk * R, kvb.data() + h * (Dk + Dv) * R, size_t(Dk * R) * 4);
    std::memcpy(uv.data() + h * Dv * R, kvb.data() + (h * (Dk + Dv) + Dk) * R, size_t(Dv * R) * 4);
  }
  auto q_idx = HostExl3Linear(ck, ap + "indexer.wq_b", g.q_lora_rank, ih * id, false, false, q_lo.data(), 1);
  if (g.qk_rope_head_dim > 0) {
    for (int h = 0; h < ih; ++h) ApplyInterleavedRope(q_idx.data() + h * id, id, mtp_pos, g.indexer_rope_theta);
  }
  const auto wp = LoadTensorF32(ck, ap + "indexer.weights_proj.weight", static_cast<size_t>(ih * H));
  const auto ape = LoadTensorF32(ck, LayerPrefix(1) + "self_attn.indexer.index_kpool_compress_ape",
                                 static_cast<size_t>(g.index_kpool * id));
  const int seq = mtp_pos + 1;
  const int n_blocks = (seq + g.index_kpool - 1) / g.index_kpool;
  std::vector<float> kpool(static_cast<size_t>(n_blocks * id));
  for (int b = 0; b < n_blocks; ++b) {
    const int b0 = b * g.index_kpool;
    const int cnt = std::min(g.index_kpool, seq - b0);
    DsaIndexerCompressBlock(st.idx_k.data() + b0 * id, st.idx_g.data() + b0 * id, ape.data(), cnt, id,
                            kpool.data() + b * id);
  }
  std::vector<float> iw(ih);
  MatVecBias(wp.data(), nullptr, sn.data(), ih, H, iw.data());
  const auto sel = DsaIndexerSelectTopK(q_idx.data(), iw.data(), kpool.data(), ih, id, mtp_pos, g.index_kpool,
                                        g.index_topk, g.index_kpool_always_select_tail);
  std::vector<float> ckv_deq(static_cast<size_t>(seq * R));
  for (int p = 0; p < seq; ++p) {
    DequantizeLatentKvFp8(st.mtp_mla_fp8.data() + p * R, st.mtp_mla_sc[p], R, ckv_deq.data() + p * R);
  }
  std::vector<float> mla_out(static_cast<size_t>(nh * Dv));
  MlaAbsorbedDecode(q.data(), ckv_deq.data(), uk.data(), uv.data(), nh, Dk, Dv, R, sel, mla_out.data());
  const auto aout = HostExl3Linear(ck, ap + "o_proj", nh * Dv, H, false, false, mla_out.data(), 1);
  for (int i = 0; i < H; ++i) x[i] += aout[i];

  if (!compute_logits) return {};

  const auto pn = LoadTensorF32(ck, lp + "post_attention_layernorm.weight", static_cast<size_t>(H));
  RmsNorm(x.data(), pn.data(), H, g.rms_norm_eps, sn.data());
  const std::string mp = lp + "mlp.";
  const auto rw = LoadTensorF32(ck, mp + "gate.weight", static_cast<size_t>(g.n_routed_experts * H));
  const auto cb = LoadTensorF32(ck, mp + "gate.e_score_correction_bias", static_cast<size_t>(g.n_routed_experts));
  const auto sg = HostExl3Linear(ck, mp + "shared_experts.gate_proj", H, g.moe_intermediate_size, false, false, sn.data(), 1);
  const auto su = HostExl3Linear(ck, mp + "shared_experts.up_proj", H, g.moe_intermediate_size, false, false, sn.data(), 1);
  std::vector<float> smid(sg.size());
  ClampedSwiGluVec(sg.data(), su.data(), smid.size(), g.swiglu_limit, smid.data());
  const auto sout = HostExl3Linear(ck, mp + "shared_experts.down_proj", g.moe_intermediate_size, H, false, false, smid.data(), 1);
  std::vector<float> rlog(g.n_routed_experts);
  MatVecBias(rw.data(), nullptr, sn.data(), g.n_routed_experts, H, rlog.data());
  const auto rr = RouteMoeSigmoidNoAuxTc(rlog.data(), cb.data(), g.n_routed_experts, g.num_experts_per_tok, g.n_group,
                                         g.topk_group, g.norm_topk_prob, g.routed_scaling_factor);
  for (int i = 0; i < H; ++i) x[i] += sout[i];
  for (size_t k = 0; k < rr.expert_ids.size(); ++k) {
    const std::string ep = mp + "experts." + std::to_string(rr.expert_ids[k]) + ".";
    const auto eg = HostExl3Linear(ck, ep + "gate_proj", H, g.moe_intermediate_size, true, false, sn.data(), 1);
    const auto eu = HostExl3Linear(ck, ep + "up_proj", H, g.moe_intermediate_size, true, false, sn.data(), 1);
    std::vector<float> emid(g.moe_intermediate_size);
    ClampedSwiGluVec(eg.data(), eu.data(), emid.size(), g.swiglu_limit, emid.data());
    const auto ed = HostExl3Linear(ck, ep + "down_proj", g.moe_intermediate_size, H, true, false, emid.data(), 1);
    for (int i = 0; i < H; ++i) x[i] += rr.expert_weights[k] * ed[i];
  }
  const auto shn = LoadTensorF32(ck, lp + "shared_head.norm.weight", static_cast<size_t>(H));
  RmsNorm(x.data(), shn.data(), H, g.rms_norm_eps, sn.data());
  return HostExl3Linear(ck, "lm_head", H, g.vocab_size, false, false, sn.data(), 1);
}

std::vector<float> HostTextForward(st::Checkpoint& ck, const Glm5NextConfig& cfg, const std::vector<int>& tokens,
                                   const std::vector<float>* img_emb, HostState& st) {
  const auto& g = cfg.geom;
  const int T = static_cast<int>(tokens.size());
  const int H = g.hidden_size;
  const int M = g.hc_mult;
  const auto emb = LoadTensorF32(ck, "model.language_model.embed_tokens.weight", static_cast<size_t>(g.vocab_size * H));

  std::vector<float> streams(static_cast<size_t>(T * M * H));
  int img_i = 0;
  for (int t = 0; t < T; ++t) {
    const float* src = (img_emb && tokens[static_cast<size_t>(t)] == g.image_token_id)
                           ? (img_emb->data() + static_cast<size_t>(img_i++) * H)
                           : (emb.data() + static_cast<size_t>(tokens[static_cast<size_t>(t)]) * H);
    for (int s = 0; s < M; ++s) {
      std::memcpy(streams.data() + (t * M + s) * H, src, static_cast<size_t>(H) * sizeof(float));
    }
  }

  auto mhc_pre = [&](const std::string& lp, const char* tag, std::vector<float>& h_pre_all,
                     std::vector<float>& h_post_all, std::vector<float>& h_res_all, std::vector<float>& sub_in) {
    const auto base = LoadTensorF32(ck, lp + tag + "base", static_cast<size_t>(2 * M + M * M));
    const auto fn = LoadTensorF32(ck, lp + tag + "fn", static_cast<size_t>((2 * M + M * M) * M * H));
    const auto sc = LoadTensorF32(ck, lp + tag + "scale", 3);
    h_pre_all.resize(static_cast<size_t>(T * M));
    h_post_all.resize(static_cast<size_t>(T * M));
    h_res_all.resize(static_cast<size_t>(T * M * M));
    sub_in.resize(static_cast<size_t>(T * H));
    for (int t = 0; t < T; ++t) {
      const MhcCoeffs c = MhcComputeDynamicCoeffs(streams.data() + t * M * H, M, H, fn.data(), sc.data(), base.data(),
                                                  g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps);
      std::memcpy(h_pre_all.data() + t * M, c.h_pre.data(), size_t(M) * 4);
      std::memcpy(h_post_all.data() + t * M, c.h_post.data(), size_t(M) * 4);
      std::memcpy(h_res_all.data() + t * M * M, c.h_res.data(), size_t(M * M) * 4);
      MhcPreMix(streams.data() + t * M * H, h_pre_all.data() + t * M, M, H, sub_in.data() + t * H);
    }
  };

  auto mhc_post = [&](const std::vector<float>& sub_out, const std::vector<float>& h_res_all,
                      const std::vector<float>& h_post_all) {
    std::vector<float> next(streams.size());
    for (int t = 0; t < T; ++t) {
      MhcPostResUpdate(streams.data() + t * M * H, sub_out.data() + t * H, h_res_all.data() + t * M * M,
                       h_post_all.data() + t * M, M, H, next.data() + t * M * H);
    }
    streams = std::move(next);
  };

  // Layer 0: KDA + Dense MLP.
  {
    const std::string lp = LayerPrefix(0);
    std::vector<float> hp, hpo, hr, sin, sn(static_cast<size_t>(T * H));
    mhc_pre(lp, "hc_attn_", hp, hpo, hr, sin);
    const auto in_n = LoadTensorF32(ck, lp + "input_layernorm.weight", static_cast<size_t>(H));
    for (int t = 0; t < T; ++t) RmsNorm(sin.data() + t * H, in_n.data(), H, g.rms_norm_eps, sn.data() + t * H);

    const std::string ap = lp + "self_attn.";
    const int kw = g.KdaProjWidth(), nh = g.kda_num_heads, hd = g.kda_head_dim;
    const auto qkv = HostExl3Linear(ck, ap + "qkv_proj", H, 3 * kw, false, false, sn.data(), T);
    const auto conv_w = LoadTensorF32(ck, ap + "conv1d.weight", static_cast<size_t>(3 * kw * 4));
    const auto b_w = LoadTensorF32(ck, ap + "b_proj.weight", static_cast<size_t>(nh * H));
    const auto fa_w = LoadTensorF32(ck, ap + "f_a_proj.weight", static_cast<size_t>(32 * H));
    const auto fb_w = LoadTensorF32(ck, ap + "f_b_proj.weight", static_cast<size_t>(kw * 32));
    const auto ga_w = LoadTensorF32(ck, ap + "g_a_proj.weight", static_cast<size_t>(32 * H));
    const auto gb_w = LoadTensorF32(ck, ap + "g_b_proj.weight", static_cast<size_t>(kw * 32));
    const auto alog = LoadTensorF32(ck, ap + "A_log", static_cast<size_t>(nh));
    const auto dtb = LoadTensorF32(ck, ap + "dt_bias", static_cast<size_t>(kw));
    const auto on = LoadTensorF32(ck, ap + "o_norm.weight", static_cast<size_t>(hd));

    std::vector<float> attn_out(static_cast<size_t>(T * kw));
    for (int t = 0; t < T; ++t) {
      std::vector<float> qc(static_cast<size_t>(3 * kw));
      CausalShortConv1dStep(qkv.data() + t * 3 * kw, conv_w.data(), nullptr, 3 * kw, 4, true, st.kda_conv.data(),
                            qc.data());
      std::vector<float> q(kw), k(kw), v(kw), beta(nh);
      MatVecBias(b_w.data(), nullptr, sn.data() + t * H, nh, H, beta.data());
      for (int h = 0; h < nh; ++h) {
        beta[h] = 1.0f / (1.0f + std::exp(-beta[h]));
        double sq = 0.0, sk = 0.0;
        for (int d = 0; d < hd; ++d) {
          sq += double(qc[h * hd + d]) * double(qc[h * hd + d]);
          sk += double(qc[kw + h * hd + d]) * double(qc[kw + h * hd + d]);
        }
        const double iq = 1.0 / std::sqrt(sq + 1e-6), ik = 1.0 / std::sqrt(sk + 1e-6);
        for (int d = 0; d < hd; ++d) {
          q[h * hd + d] = static_cast<float>(qc[h * hd + d] * iq);
          k[h * hd + d] = static_cast<float>(qc[kw + h * hd + d] * ik);
          v[h * hd + d] = qc[2 * kw + h * hd + d];
        }
      }
      std::vector<float> fa(32), f(kw), ga(32), gv(kw), ld(kw);
      MatVecBias(fa_w.data(), nullptr, sn.data() + t * H, 32, H, fa.data());
      MatVecBias(fb_w.data(), nullptr, fa.data(), kw, 32, f.data());
      for (int h = 0; h < nh; ++h) {
        for (int d = 0; d < hd; ++d) {
          ld[h * hd + d] = KdaLogDecay(f[h * hd + d], alog[h], dtb[h * hd + d], g.kda_gate_lower_bound);
        }
      }
      MatVecBias(ga_w.data(), nullptr, sn.data() + t * H, 32, H, ga.data());
      MatVecBias(gb_w.data(), nullptr, ga.data(), kw, 32, gv.data());
      for (int h = 0; h < nh; ++h) {
        KdaRecurrentStep(q.data() + h * hd, k.data() + h * hd, v.data() + h * hd, ld.data() + h * hd, beta[h], hd,
                         1.0f / std::sqrt(float(hd)), st.kda_s.data() + h * hd * hd, attn_out.data() + t * kw + h * hd);
      }
      for (int h = 0; h < nh; ++h) {
        float* row = attn_out.data() + t * kw + h * hd;
        RmsNorm(row, on.data(), hd, g.rms_norm_eps, row);
        for (int d = 0; d < hd; ++d) row[d] *= 1.0f / (1.0f + std::exp(-gv[h * hd + d]));
      }
    }
    const auto aout = HostExl3Linear(ck, ap + "o_proj", kw, H, false, false, attn_out.data(), T);
    mhc_post(aout, hr, hpo);

    mhc_pre(lp, "hc_ffn_", hp, hpo, hr, sin);
    const auto pn = LoadTensorF32(ck, lp + "post_attention_layernorm.weight", static_cast<size_t>(H));
    for (int t = 0; t < T; ++t) RmsNorm(sin.data() + t * H, pn.data(), H, g.rms_norm_eps, sn.data() + t * H);
    const auto mg = HostExl3Linear(ck, lp + "mlp.gate_proj", H, g.intermediate_size, false, false, sn.data(), T);
    const auto mu = HostExl3Linear(ck, lp + "mlp.up_proj", H, g.intermediate_size, false, false, sn.data(), T);
    std::vector<float> mid(static_cast<size_t>(T * g.intermediate_size));
    ClampedSwiGluVec(mg.data(), mu.data(), mid.size(), g.swiglu_limit, mid.data());
    const auto md = HostExl3Linear(ck, lp + "mlp.down_proj", g.intermediate_size, H, false, false, mid.data(), T);
    mhc_post(md, hr, hpo);
  }

  // Layer 1: MLA + DSA + MoE (K2.5 & K3.5).
  {
    const std::string lp = LayerPrefix(1);
    std::vector<float> hp, hpo, hr, sin, sn(static_cast<size_t>(T * H));
    mhc_pre(lp, "hc_attn_", hp, hpo, hr, sin);
    const auto in_n = LoadTensorF32(ck, lp + "input_layernorm.weight", static_cast<size_t>(H));
    for (int t = 0; t < T; ++t) RmsNorm(sin.data() + t * H, in_n.data(), H, g.rms_norm_eps, sn.data() + t * H);

    const std::string ap = lp + "self_attn.";
    const int R = g.kv_lora_rank, nh = g.num_attention_heads, Dk = g.qk_nope_head_dim, Dv = g.v_head_dim;
    const int ih = g.index_n_heads, id = g.index_head_dim;
    auto q_lo = HostExl3Linear(ck, ap + "q_a_proj", H, g.q_lora_rank, false, false, sn.data(), T);
    const auto qan = LoadTensorF32(ck, ap + "q_a_layernorm.weight", static_cast<size_t>(g.q_lora_rank));
    for (int t = 0; t < T; ++t) RmsNorm(q_lo.data() + t * g.q_lora_rank, qan.data(), g.q_lora_rank, g.rms_norm_eps, q_lo.data() + t * g.q_lora_rank);
    const auto q = HostExl3Linear(ck, ap + "q_b_proj", g.q_lora_rank, g.MlaQWidth(), false, false, q_lo.data(), T);
    auto ckv = HostExl3Linear(ck, ap + "kv_a_proj_with_mqa", H, R, false, false, sn.data(), T);
    const auto kvan = LoadTensorF32(ck, ap + "kv_a_layernorm.weight", static_cast<size_t>(R));
    for (int t = 0; t < T; ++t) {
      RmsNorm(ckv.data() + t * R, kvan.data(), R, g.rms_norm_eps, ckv.data() + t * R);
      QuantizeLatentKvFp8(ckv.data() + t * R, R, st.mla_fp8.data() + (st.pos + t) * R, &st.mla_sc[st.pos + t]);
    }
    const auto kvb = LoadTensorF32(ck, ap + "kv_b_proj.weight", static_cast<size_t>(nh * (Dk + Dv) * R));
    std::vector<float> uk(static_cast<size_t>(nh * Dk * R)), uv(static_cast<size_t>(nh * Dv * R));
    for (int h = 0; h < nh; ++h) {
      std::memcpy(uk.data() + h * Dk * R, kvb.data() + h * (Dk + Dv) * R, size_t(Dk * R) * 4);
      std::memcpy(uv.data() + h * Dv * R, kvb.data() + (h * (Dk + Dv) + Dk) * R, size_t(Dv * R) * 4);
    }

    auto q_idx = HostExl3Linear(ck, ap + "indexer.wq_b", g.q_lora_rank, ih * id, false, false, q_lo.data(), T);
    const auto wp = LoadTensorF32(ck, ap + "indexer.weights_proj.weight", static_cast<size_t>(ih * H));
    const auto wk = LoadTensorF32(ck, ap + "indexer.wk.weight", static_cast<size_t>(id * H));
    const auto knw = LoadTensorF32(ck, ap + "indexer.k_norm.weight", static_cast<size_t>(id));
    const auto knb = LoadTensorF32(ck, ap + "indexer.k_norm.bias", static_cast<size_t>(id));
    const auto ape = LoadTensorF32(ck, ap + "indexer.index_kpool_compress_ape", static_cast<size_t>(g.index_kpool * id));
    const auto cg = LoadTensorF32(ck, ap + "indexer.index_kpool_compress_gate", static_cast<size_t>(id * H));

    for (int t = 0; t < T; ++t) {
      float* kp = st.idx_k.data() + (st.pos + t) * id;
      MatVecBias(wk.data(), nullptr, sn.data() + t * H, id, H, kp);
      LayerNorm(kp, knw.data(), knb.data(), id, 1e-6f, kp);
      if (g.qk_rope_head_dim > 0) ApplyInterleavedRope(kp, id, st.pos + t, g.indexer_rope_theta);
      MatVecBias(cg.data(), nullptr, sn.data() + t * H, id, H, st.idx_g.data() + (st.pos + t) * id);
      if (g.qk_rope_head_dim > 0) {
        for (int h = 0; h < ih; ++h) {
          ApplyInterleavedRope(q_idx.data() + (t * ih + h) * id, id, st.pos + t, g.indexer_rope_theta);
        }
      }
    }

    std::vector<float> mla_out(static_cast<size_t>(T * nh * Dv));
    for (int t = 0; t < T; ++t) {
      const int seq = st.pos + t + 1;
      const int n_blocks = (seq + g.index_kpool - 1) / g.index_kpool;
      std::vector<float> kpool(static_cast<size_t>(n_blocks * id));
      for (int b = 0; b < n_blocks; ++b) {
        const int b0 = b * g.index_kpool;
        const int cnt = std::min(g.index_kpool, seq - b0);
        DsaIndexerCompressBlock(st.idx_k.data() + b0 * id, st.idx_g.data() + b0 * id, ape.data(), cnt, id,
                                kpool.data() + b * id);
      }
      std::vector<float> iw(ih);
      MatVecBias(wp.data(), nullptr, sn.data() + t * H, ih, H, iw.data());
      const auto sel = DsaIndexerSelectTopK(q_idx.data() + t * ih * id, iw.data(), kpool.data(), ih, id, seq - 1,
                                            g.index_kpool, g.index_topk, g.index_kpool_always_select_tail);
      std::vector<float> ckv_deq(static_cast<size_t>(seq * R));
      for (int p = 0; p < seq; ++p) DequantizeLatentKvFp8(st.mla_fp8.data() + p * R, st.mla_sc[p], R, ckv_deq.data() + p * R);
      MlaAbsorbedDecode(q.data() + t * nh * Dk, ckv_deq.data(), uk.data(), uv.data(), nh, Dk, Dv, R, sel,
                        mla_out.data() + t * nh * Dv);
    }
    const auto aout = HostExl3Linear(ck, ap + "o_proj", nh * Dv, H, false, false, mla_out.data(), T);
    mhc_post(aout, hr, hpo);

    mhc_pre(lp, "hc_ffn_", hp, hpo, hr, sin);
    const auto pn = LoadTensorF32(ck, lp + "post_attention_layernorm.weight", static_cast<size_t>(H));
    for (int t = 0; t < T; ++t) RmsNorm(sin.data() + t * H, pn.data(), H, g.rms_norm_eps, sn.data() + t * H);

    const std::string mp = lp + "mlp.";
    const auto rw = LoadTensorF32(ck, mp + "gate.weight", static_cast<size_t>(g.n_routed_experts * H));
    const auto cb = LoadTensorF32(ck, mp + "gate.e_score_correction_bias", static_cast<size_t>(g.n_routed_experts));
    const auto sg = HostExl3Linear(ck, mp + "shared_experts.gate_proj", H, g.moe_intermediate_size, false, false, sn.data(), T);
    const auto su = HostExl3Linear(ck, mp + "shared_experts.up_proj", H, g.moe_intermediate_size, false, false, sn.data(), T);
    std::vector<float> smid(sg.size());
    ClampedSwiGluVec(sg.data(), su.data(), smid.size(), g.swiglu_limit, smid.data());
    const auto sout = HostExl3Linear(ck, mp + "shared_experts.down_proj", g.moe_intermediate_size, H, false, false, smid.data(), T);

    std::vector<float> moe_out(static_cast<size_t>(T * H), 0.0f);
    for (int t = 0; t < T; ++t) {
      std::vector<float> rlog(g.n_routed_experts);
      MatVecBias(rw.data(), nullptr, sn.data() + t * H, g.n_routed_experts, H, rlog.data());
      const auto rr = RouteMoeSigmoidNoAuxTc(rlog.data(), cb.data(), g.n_routed_experts, g.num_experts_per_tok,
                                             g.n_group, g.topk_group, g.norm_topk_prob, g.routed_scaling_factor);
      for (int i = 0; i < H; ++i) moe_out[t * H + i] = sout[t * H + i];
      for (size_t k = 0; k < rr.expert_ids.size(); ++k) {
        const std::string ep = mp + "experts." + std::to_string(rr.expert_ids[k]) + ".";
        const auto eg = HostExl3Linear(ck, ep + "gate_proj", H, g.moe_intermediate_size, true, false, sn.data() + t * H, 1);
        const auto eu = HostExl3Linear(ck, ep + "up_proj", H, g.moe_intermediate_size, true, false, sn.data() + t * H, 1);
        std::vector<float> emid(g.moe_intermediate_size);
        ClampedSwiGluVec(eg.data(), eu.data(), emid.size(), g.swiglu_limit, emid.data());
        const auto ed = HostExl3Linear(ck, ep + "down_proj", g.moe_intermediate_size, H, true, false, emid.data(), 1);
        for (int i = 0; i < H; ++i) moe_out[t * H + i] += rr.expert_weights[k] * ed[i];
      }
    }
    mhc_post(moe_out, hr, hpo);
  }

  const auto fn = LoadTensorF32(ck, "model.language_model.norm.weight", static_cast<size_t>(H));
  std::vector<float> collapsed(static_cast<size_t>(T * H));
  std::vector<float> cw(M, 1.0f / static_cast<float>(M));
  for (int t = 0; t < T; ++t) {
    MhcPreMix(streams.data() + t * M * H, cw.data(), M, H, collapsed.data() + t * H);
    RmsNorm(collapsed.data() + t * H, fn.data(), H, g.rms_norm_eps, collapsed.data() + t * H);
  }
  const int pos0 = st.pos;
  const std::vector<float> prev_h = st.last_h;
  for (int t = 0; t < T; ++t) {
    st.all_h.emplace_back(collapsed.begin() + t * H, collapsed.begin() + (t + 1) * H);
  }
  st.last_h.assign(collapsed.end() - H, collapsed.end());
  st.pos += T;

  // Warm host MTP Layer-45 KV cache on committed pairs using post-final-norm hidden states.
  if (pos0 > 0) (void)HostMtpStep(ck, cfg, prev_h.data(), tokens[0], pos0 - 1, false, st);
  for (int t = 1; t < T; ++t) {
    (void)HostMtpStep(ck, cfg, collapsed.data() + (t - 1) * H, tokens[static_cast<size_t>(t)], pos0 + t - 1, false, st);
  }

  return HostExl3Linear(ck, "lm_head", H, g.vocab_size, false, false, st.last_h.data(), 1);
}

void CollectLine(const char* line, size_t len, void* ud) {
  static_cast<std::vector<std::string>*>(ud)->emplace_back(line, len);
}

// A fresh slot restored at a natural boundary must reproduce every bit of every suffix logit.
// Keep forwarding greedy tokens so an error hidden by the first argmax cannot pass the test.
void CheckCheckpointLogits(const Glm5NextDeviceWeights& dw) {
  Glm5NextDeviceWorkspace ws(dw.cfg, 48, 96, dw.max_kda_rank, 8);
  std::vector<int> prefix(32);
  std::iota(prefix.begin(), prefix.end(), 10);
  const size_t budget = 1u << 20;
  using Pool = ReservedFrontiers<Glm5NextDeviceState, Glm5NextPinnedBuffer>;
  CHECK(Pool(dw.cfg, {96}, budget, UINT64_MAX, 0).ReservedBytes() == 0);
  Pool reserved(dw.cfg, {96}, budget, 0, budget);
  CHECK(reserved.ReservedBytes() > 0 && reserved.ReservedBytes() <= 3 * budget / 4);
  crucible::ConversationPolicy policy;
  policy.prefill_rows = 16;
  auto extended = prefix;
  extended.push_back(12);
  for (bool mtp : {false, true}) {
    Glm5NextDeviceState cold(dw.cfg, 96);
    Glm5NextForwardTokensGpu(dw, prefix, nullptr, nullptr, cold, ws, true, mtp);
    PrefixSnapshot checkpoint(cold, PrefixSnapshot::Bytes(cold));
    Glm5NextDeviceState warm(dw.cfg, 96);
    checkpoint.Restore(warm);
    auto owner = reserved.Acquire(96, {}, policy, mtp);
    checkpoint.Restore(*owner->state);
    CHECK(owner->Save(prefix, policy, mtp, {}));
    owner.reset();
    auto resumed = reserved.Acquire(96, extended, policy, mtp);
    CHECK(resumed->state->pos == int(prefix.size()));
    auto& prepaid = *resumed->state;
    std::vector<int> suffix{12, 72, 23, 45, 98, 16, 11, 40, 54};
    for (int step = 0; step < 8; ++step) {
      auto ref = Glm5NextForwardTokensGpu(dw, suffix, nullptr, nullptr, cold, ws, true, mtp);
      auto got = Glm5NextForwardTokensGpu(dw, suffix, nullptr, nullptr, warm, ws, true, mtp);
      CHECK(ref.size() == size_t(dw.cfg.geom.vocab_size));
      CHECK(got.size() == ref.size() && std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0);
      auto from_reserved = Glm5NextForwardTokensGpu(dw, suffix, nullptr, nullptr, prepaid, ws, true, mtp);
      CHECK(from_reserved.size() == ref.size() && std::memcmp(ref.data(), from_reserved.data(),
                                                               ref.size() * sizeof(float)) == 0);
      suffix = {int(std::max_element(ref.begin(), ref.end()) - ref.begin())};
    }
  }
}

// Compare paged prefix replay, including MTP, to cold controls on the same live plugin.
void CheckPrefixReplay(const crucible_plugin_v1_t& plugin, const fs::path& ckpt, const char* budget,
                       const fs::path& image_path, const std::string& digest, bool reserved = false) {
  const char* args[] = {"--ctx", "64", "--streams", "1", "--prefill", "16",
                        "--host-reserve-mib", "1024", "--conversation-cache-mib", budget, "--vision", "1",
                        "--slot-checkpoints", reserved ? "1" : "0"};
  crucible_serve_cfg_t cfg{sizeof(cfg), ckpt.c_str(), args, std::size(args)};
  std::vector<std::string> lines;
  crucible_serve_t* server = nullptr;
  int32_t status = -1;
  CHECK(plugin.serve_start(&cfg, CollectLine, &lines, &server, &status) == CRUCIBLE_OK);
  if (!server) return;
  auto send = [&](const std::string& command) {
    const size_t start = lines.size();
    CHECK(plugin.serve_command(server, command.data(), command.size()) == CRUCIBLE_OK);
    for (size_t i = start; i < lines.size(); ++i)
      CHECK(lines[i].find(R"("event":"error")") == std::string::npos);
  };
  auto run = [&](int id, char tenant, const std::string& ids, const char* mode, int expected_cached, int spec,
                 const std::string& image = "", int seed = -1) {
    auto number = std::to_string(id);
    const auto sampling = seed < 0 ? std::string("0") :
        R"(1.0,"top_p":0.95,"top_k":3,"presence_penalty":0.5,"seed":)" + std::to_string(seed);
    lines.clear();
    send("{\"op\":\"open\",\"request_id\":" + number + ",\"request\":{\"ids\":[" + ids +
         "],\"temperature\":" + sampling + ",\"spec\":" + std::to_string(spec) + ",\"max_tokens\":4,\"stop_ids\":[]," +
         "\"tenant\":\"" + std::string(64, tenant) + "\",\"cache_control\":\"" + mode + "\"" + image + "}}");
    // Measure progress from the actual restore. A wrong expectation must not strand the only slot.
    constexpr std::string_view cached = R"("cached_tokens":)";
    const bool opened = !lines.empty() && lines.front().find(R"("event":"opened")") != std::string::npos;
    CHECK(opened);
    if (!opened) return std::vector<int>{};
    const auto cached_at = lines.front().find(cached);
    CHECK(cached_at != std::string::npos);
    int position = cached_at == std::string::npos ? 0 : std::stoi(lines.front().substr(cached_at + cached.size()));
    CHECK(position == expected_cached);
    for (;;) {
      const auto start = lines.size();
      send("{\"op\":\"prefill\",\"request_id\":" + number + "}");
      bool emitted = false;
      int next = 0;
      for (size_t i = start; i < lines.size(); ++i) {
        const auto& line = lines[i];
        emitted |= line.find("\"event\":\"token\"") != std::string::npos;
        const auto field = line.find("\"cursor\":");
        if (field != std::string::npos) next = std::stoi(line.substr(field + 9));
      }
      if (emitted) break;
      CHECK(next > position && next < 64);
      if (next <= position || next >= 64) {
        send(R"({"op":"close","request_id":)" + number + "}");
        return std::vector<int>{};
      }
      position = next;
    }
    std::vector<int> tokens;
    size_t cursor = 0;
    for (int step = 0; step < 5; ++step) {
      while (cursor < lines.size()) {
        const auto& line = lines[cursor++];
        if (line.find("\"event\":\"token\"") != std::string::npos)
          tokens.push_back(std::stoi(line.substr(line.find("\"id\":") + 5)));
        if (line.find("\"event\":\"done\"") != std::string::npos) {
          CHECK(line.find("\"cached_tokens\":" + std::to_string(expected_cached) + ",") != std::string::npos);
          CHECK(tokens.size() == 4);
          return tokens;
        }
      }
      send("{\"op\":\"" + std::string(spec ? "verify_step" : "step") + "\",\"request_ids\":[" + number + "]}");
    }
    CHECK(false);
    send(R"({"op":"close","request_id":)" + number + "}");
    return tokens;
  };
  std::string base;
  for (int i = 0; i < 36; ++i) base += (i ? "," : "") + std::to_string(10 + i);
  // Zero selects the default paged budget. Neither slot setting saves logits: a retry must run
  // the last token. Exact mode saves prompt ends but skips the intermediate 16-row cuts.
  const bool exact = crucible::NumericsExact();
  const auto retry_cut = [exact](int length) { return exact ? 0 : (length - 1) / 16 * 16; };
  auto cold = run(1, '1', base, "bypass", 0, 0);
  CHECK(run(2, '1', base, "auto", 0, 0) == cold);
  // AR and MTP have separate cache keys because AR skips draft warming.
  CHECK(run(3, '1', base, "auto", 0, 3) == cold);
  const int retry = retry_cut(36);
  CHECK(run(13, '1', base, "auto", retry, 3) == cold);
  CHECK(run(14, '1', base, "auto", retry, 0) == cold);
  auto first_seed = run(15, '1', base, "auto", retry, 3, "", 79);
  auto second_seed = run(16, '1', base, "auto", retry, 3, "", 91);
  // An extension can reuse the entire earlier prompt, including its partial last chunk.
  auto extended = run(5, '1', base + ",53", "auto", 36, 3);
  CHECK(run(17, '1', base, "bypass", 0, 0, "", 79) == first_seed);
  CHECK(run(18, '1', base, "bypass", 0, 0, "", 91) == second_seed);
  CHECK(run(4, '1', base + ",53", "bypass", 0, 0) == extended);
  CHECK(run(6, '2', base, "auto", 0, 0) == cold);
  CHECK(run(7, '1', base, "refresh", 0, 0) == cold);
  auto edited = "99" + base.substr(2);
  auto edited_cold = run(8, '1', edited, "bypass", 0, 0);
  CHECK(run(9, '1', edited, "auto", 0, 0) == edited_cold);
  // Same token key as a text entry, but offset 2 now denotes an image embedding.
  std::string image_ids = base;
  image_ids.replace(image_ids.find("12"), 2, "125");
  std::string image = ",\"images\":[{\"offset\":2,\"height\":8,\"width\":8,\"digest\":\"" +
                      digest + "\",\"path\":\"" + image_path.string() + "\"}]";
  run(10, '1', image_ids, "auto", 0, 0);
  auto image_cold = run(11, '1', image_ids, "bypass", 0, 0, image);
  CHECK(run(12, '1', image_ids, "auto", 0, 0, image) == image_cold);
  if (std::string_view(budget) == "1") {
    for (int length : {31, 32, 33}) {
      std::string ids;
      for (int i = 0; i < length; ++i) ids += (i ? "," : "") + std::to_string(length);
      auto first = run(100 + length, '5', ids, "auto", 0, 0);
      CHECK(run(200 + length, '5', ids, "auto", retry_cut(length), 0) == first);
      auto longer = run(400 + length, '5', ids + ",53", "auto", length, 0);
      CHECK(run(500 + length, '5', ids + ",53", "bypass", 0, 0) == longer);
    }
    // Give two tenants the same shared prefix. Only one keeps using it under the 1 MiB budget.
    auto branch = [](int system_id, int private_id, int length = 36) {
      std::string ids;
      for (int i = 0; i < length; ++i)
        ids += (i ? "," : "") + std::to_string(i < 16 ? system_id : private_id);
      return ids;
    };
    const std::string common = ",\"shared_prefix_tokens\":19";  // round down to the grid
    auto share = [&](int id, char tenant) {
      // Exact mode needs a prompt that ends at the shared cut.
      if (exact) run(id, tenant, branch(9, 41, 16), "auto", 0, 0);
      else run(id, tenant, branch(9, 41), "auto", 0, 0, common);
      run(id + 1, tenant, branch(9, 42), "auto", 16, 0, common);
    };
    // Start the active tenant last so its first reuse also follows only three unrelated prompts.
    share(80, '7');
    share(20, '3');
    for (int i = 0; i < 48; ++i) {
      run(22 + i, '3', branch(50 + i, 41), "auto", 0, 0);
      // A hit resets the checkpoint age. The shared hint alone does not pin it.
      if (i % 3 == 2) run(300 + i, '3', branch(9, 50 + i), "auto", 16, 0, common);
    }
    run(71, '3', branch(50, 41), "auto", 0, 0);
    auto control = run(72, '3', branch(9, 43), "bypass", 0, 0);
    CHECK(run(70, '7', branch(9, 43), "auto", 0, 0, common) == control);
    CHECK(run(73, '3', branch(9, 43), "auto", 16, 0, common) == control);
    CHECK(run(74, '4', branch(9, 43), "auto", 0, 0, common) == control);
    if (reserved) {
      // The shared point can also be the deepest point. Its portable copy must survive slot reuse.
      const std::string shared_end = ",\"shared_prefix_tokens\":35";
      const auto shared_only = branch(10, 48);
      auto expected = run(75, '6', shared_only, "auto", 0, 0, shared_end);
      run(76, '6', branch(12, 49), "auto", 0, 0);
      run(77, '6', branch(13, 50), "auto", 0, 0);
      auto follow = run(79, '6', shared_only + ",53", "auto", 36, 0, shared_end);
      CHECK(run(82, '6', shared_only + ",53", "bypass", 0, 0) == follow);
      CHECK(run(78, '6', shared_only, "auto", retry, 0, shared_end) == expected);
    }
  }
  CHECK(plugin.serve_stop(server, &status) == CRUCIBLE_OK && status == 0);
}

std::string Sha256Image(int h, int w, const std::vector<uint8_t>& rgb) {
  uint8_t shape[8];
  for (int i = 0; i < 4; ++i) {
    shape[i] = uint8_t(uint32_t(h) >> (8 * i));
    shape[4 + i] = uint8_t(uint32_t(w) >> (8 * i));
  }
  crucible::Sha256 hash;
  hash.Update(shape, sizeof(shape));
  hash.Update(rgb.data(), rgb.size());
  return hash.HexDigest();
}

}  // namespace

int main(int argc, char** argv) {
  // Set runtime memory defaults before any HIP call spawns ROCr threads so plugin serve_start passes its guard.
  CHECK(crucible::SetRuntimeMemoryDefaults());
  const fs::path tmp = fs::temp_directory_path() / ("crucible_glm5next_e2e_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  const fs::path ckpt_dir = tmp / "ckpt";
  WriteSyntheticExl3Checkpoint(ckpt_dir);

  const Glm5NextConfig cfg = LoadGlm5NextConfig(ckpt_dir.string());
  st::Checkpoint ck(ckpt_dir.string());

  // 1. Load real EXL3 mul1 GPU weights into 3 contiguous arenas.
  const Glm5NextDeviceWeights dw = LoadGlm5NextGpuWeightsFromCheckpoint(ckpt_dir.string(), cfg);
  CHECK(dw.format == PackFormat::kExl3Mul1);
  CHECK(dw.AllocationCount() == 4);  // 2 MoE arenas (layer 1 + MTP layer 2) + arena1 + arena2
  CHECK(dw.layers[1].moe.experts[0].gate.k == 25);  // K=2.5 half-integer!
  CHECK(dw.layers[1].moe.experts[1].gate.k == 35);  // K=3.5 half-integer!
  CHECK(dw.layers[1].moe.experts[2].gate.k == 4);   // K=4 integer!
  CHECK(dw.lm_head.k == 6);
  CHECK(dw.vision.loaded && dw.vision.blocks[0].split_qkv);

  for (int rank : {128, 512}) CheckSharedMtpIndex(tmp / ("index-" + std::to_string(rank)), rank);
  CheckCheckpointLogits(dw);
  Glm5NextDeviceWorkspace ws(cfg, /*max_rows=*/20, /*max_ctx=*/64, dw.max_kda_rank, /*max_logit_r=*/8);
  Glm5NextDeviceState gpu_st(cfg, /*max_ctx=*/64);
  const auto rejects = [](auto launch) {
    try {
      launch();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  // Reject an incomplete shared index before either row can update the draft KV.
  CHECK(rejects([&] {
    detail::RunMlaDsaSublayerGpu(cfg.geom, dw.mtp_layers[0].mla, gpu_st.mtp_mla[0],
                                 &gpu_st.mla[gpu_st.last_mla_layer], 1, 0, ws.sub_norm, 2, ws.sub_out, ws, nullptr);
  }));
  CHECK(ws.exl3.exl3_r >= 16 && ws.exl3.xh_packed);
  for (int pad : {1, 2, 3}) {
    CHECK(rejects([&] {
      LaunchGlm5NextLinearEx(dw.lm_head, ws.sub_norm, 2, cfg.geom.vocab_size + pad, ws.logits, ws.exl3,
                             nullptr, false, false, /*dst_is_f16=*/true);
    }));
  }
  // Review P2A-C2: actual device state bytes must match ComputeGlm5NextDeviceStateAllocBytes <= PlanGlm5NextSlotBytes!
  CHECK(gpu_st.total_bytes == ComputeGlm5NextDeviceStateAllocBytes(cfg, 64));
  CHECK(gpu_st.total_bytes <= PlanGlm5NextSlotBytes(cfg, 64).TotalBytes());
  CHECK(dw.layers[1].moe.all_experts_exl3 && dw.layers[1].moe.has_half_experts && dw.layers[1].moe.has_int_experts &&
        dw.layers[1].moe.d_experts != nullptr);

  // 1b. Review P2B-M3: Verify Glm5NextExl3PrefillGemmWideKernel (K=7, 8, 25, 35 at T=10) AND R=2 GEMV (T=2, 3)!
  {
    const int kIn = 128, kOut = 128;
    std::vector<float> x10(10u * kIn);
    for (size_t i = 0; i < x10.size(); ++i) x10[i] = DeterministicVal(9001u, i, 0.25f);
    float *d_x = nullptr, *d_y = nullptr;
    HIP_OK(hipMalloc(&d_x, x10.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_y, 10u * kOut * sizeof(float)));
    HIP_OK(hipMemcpy(d_x, x10.data(), x10.size() * sizeof(float), hipMemcpyHostToDevice));
    uint64_t ks = 7700u;
    for (int k : {7, 8, 25, 35, 4}) {
      const int td = crucible::TileDwords(k);
      const size_t n_tiles = (kIn / 16u) * (kOut / 16u);
      std::vector<uint32_t> tiles(n_tiles * static_cast<size_t>(td));
      for (size_t i = 0; i < tiles.size(); ++i) tiles[i] = static_cast<uint32_t>((i * 2654435761u + (++ks)) & 0xFFFFFFFFu);
      std::vector<uint16_t> suh(kIn), svh(kOut);
      for (int i = 0; i < kIn; ++i) suh[i] = F32ToF16((i & 1) ? 0.5f : -0.5f);
      for (int i = 0; i < kOut; ++i) svh[i] = F32ToF16((i & 1) ? 0.25f : -0.25f);

      uint32_t* d_t = nullptr;
      uint16_t *d_su = nullptr, *d_sv = nullptr;
      HIP_OK(hipMalloc(&d_t, tiles.size() * sizeof(uint32_t)));
      HIP_OK(hipMalloc(&d_su, suh.size() * sizeof(uint16_t)));
      HIP_OK(hipMalloc(&d_sv, svh.size() * sizeof(uint16_t)));
      HIP_OK(hipMemcpy(d_t, tiles.data(), tiles.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(d_su, suh.data(), suh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(d_sv, svh.data(), svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

      Glm5NextLinearRef ref{};
      ref.in_dim = kIn;
      ref.out_dim = kOut;
      ref.k = k;
      ref.tiles = d_t;
      ref.suh = reinterpret_cast<const __half*>(d_su);
      ref.svh = reinterpret_cast<const __half*>(d_sv);
      for (int rows : {2, 3, 10}) {
        LaunchGlm5NextLinear(ref, d_x, rows, kOut, d_y, ws.exl3, nullptr);
        HIP_OK(hipDeviceSynchronize());
        std::vector<float> gy(static_cast<size_t>(rows) * kOut);
        HIP_OK(hipMemcpy(gy.data(), d_y, gy.size() * sizeof(float), hipMemcpyDeviceToHost));
        float max_e = 0.0f;
        std::vector<float> cy(kOut);
        for (int r = 0; r < rows; ++r) {
          HostExl3Mul1MatVec(tiles.data(), suh.data(), svh.data(), nullptr, x10.data() + static_cast<size_t>(r) * kIn,
                             kIn, kOut, k, cy.data());
          for (int c = 0; c < kOut; ++c) {
            max_e = std::max(max_e, std::fabs(cy[static_cast<size_t>(c)] - gy[static_cast<size_t>(r) * kOut + c]));
          }
        }
        CHECK(max_e < 2e-2f);
      }
      HIP_OK(hipFree(d_t));
      HIP_OK(hipFree(d_su));
      HIP_OK(hipFree(d_sv));
    }
    HIP_OK(hipFree(d_x));
    HIP_OK(hipFree(d_y));
  }

  // 2. Vision parity: 8x8 RGB image (grid 2x2 -> 1 merged vision token).
  std::vector<uint8_t> rgb(8 * 8 * 3);
  for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
  constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  std::vector<float> cthw(3 * 2 * 8 * 8);
  for (int c = 0; c < 3; ++c) {
    for (int t = 0; t < 2; ++t) {
      for (int px = 0; px < 64; ++px) {
        cthw[(c * 2 + t) * 64 + px] = (float(rgb[px * 3 + c]) / 255.0f - kMean[c]) / kStd[c];
      }
    }
  }
  const auto vis_cpu = HostVisionForward(ck, cfg, cthw, 2, 2);
  const auto vis_gpu = Glm5NextEncodeVisionGpu(dw, cthw.data(), 2, 2, ws);
  CHECK(vis_cpu.size() == vis_gpu.size() && vis_gpu.size() == 128);
  float vis_err = 0.0f;
  for (size_t i = 0; i < vis_cpu.size(); ++i) vis_err = std::max(vis_err, std::fabs(vis_cpu[i] - vis_gpu[i]));
  CHECK(vis_err < 1.5e-2f);

  // 3. Multimodal text prefill (T=18 > kGlm5NextMoeChunkTokens=16 => exercises multi-chunk MoE, mixed half+int
  //    experts K=25/35/4, WMMA prefill GEMM, and O(N) radix DSA top-K!) + decode parity!
  HostState cpu_st;
  cpu_st.kda_conv.assign(3 * 3 * 128, 0.0f);
  cpu_st.kda_s.assign(2 * 64 * 64, 0.0f);
  cpu_st.mla_fp8.assign(64 * 128, 0);
  cpu_st.mla_sc.assign(64, 0.0f);
  cpu_st.idx_k.assign(64 * 64, 0.0f);
  cpu_st.idx_g.assign(64 * 64, 0.0f);
  cpu_st.mtp_mla_fp8.assign(64 * 128, 0);
  cpu_st.mtp_mla_sc.assign(64, 0.0f);

  const std::vector<int> prompt = {3, 7, 125, 11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73};
  const std::vector<int> img_slots = {-1, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  const auto pf_cpu = HostTextForward(ck, cfg, prompt, &vis_cpu, cpu_st);
  const auto pf_gpu = Glm5NextForwardTokensGpu(dw, prompt, &vis_gpu, &img_slots, gpu_st, ws, /*last_row_only=*/true,
                                               /*warm_mtp=*/true);
  float pf_err = 0.0f;
  int top_cpu = 0, top_gpu = 0;
  for (int i = 0; i < 128; ++i) {
    pf_err = std::max(pf_err, std::fabs(pf_cpu[i] - pf_gpu[i]));
    if (pf_cpu[i] > pf_cpu[top_cpu]) top_cpu = i;
    if (pf_gpu[i] > pf_gpu[top_gpu]) top_gpu = i;
  }
  CHECK(pf_err < 3.5e-2f);
  CHECK(top_cpu == top_gpu);

  const auto dec_cpu = HostTextForward(ck, cfg, {top_cpu}, nullptr, cpu_st);
  const auto dec_gpu = Glm5NextForwardTokensGpu(dw, {top_gpu}, nullptr, nullptr, gpu_st, ws, /*last_row_only=*/true,
                                                /*warm_mtp=*/true);
  float dec_err = 0.0f;
  int dec_top_cpu = 0, dec_top_gpu = 0;
  for (int i = 0; i < 128; ++i) {
    dec_err = std::max(dec_err, std::fabs(dec_cpu[i] - dec_gpu[i]));
    if (dec_cpu[i] > dec_cpu[dec_top_cpu]) dec_top_cpu = i;
    if (dec_gpu[i] > dec_gpu[dec_top_gpu]) dec_top_gpu = i;
  }
  CHECK(dec_err < 3.5e-2f);
  CHECK(dec_top_cpu == dec_top_gpu);

  // 4. Review P2A-H3: warmed MTP Layer-45 draft logits vs warmed CPU reference + bit-exact KDA+DSA rollback!
  CHECK(gpu_st.mtp_warmed_pos == 18);
  const auto mtp_cpu = HostMtpStep(ck, cfg, cpu_st.last_h.data(), dec_top_cpu, cpu_st.pos - 1, true, cpu_st);
  const auto mtp_prop = Glm5NextProposeMtpDraftGpu(dw, gpu_st, dec_top_gpu, ws);
  float mtp_err = 0.0f;
  for (int i = 0; i < 128; ++i) mtp_err = std::max(mtp_err, std::fabs(mtp_cpu[i] - mtp_prop.logits[i]));
  CHECK(mtp_err < 3.5e-2f);
  CHECK(mtp_prop.draft_token >= 0 && mtp_prop.draft_token < 128);

  // 4b. Phase 2B (M1 + H2 + L3): Batched multi-slot concurrent decode (B=3 => R=2 + R=1 weight sharing, zero
  //     per-step hipMalloc!) vs independent single-slot decode parity + duplicate-slot pointer rejection!
  Glm5NextDeviceState slot_a1(cfg, 64), slot_b1(cfg, 64), slot_c1(cfg, 64);
  Glm5NextDeviceState slot_a2(cfg, 64), slot_b2(cfg, 64), slot_c2(cfg, 64);
  (void)Glm5NextForwardTokensGpu(dw, {3, 7, 11}, nullptr, nullptr, slot_a1, ws, true, true);
  (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, slot_b1, ws, true, true);
  (void)Glm5NextForwardTokensGpu(dw, {2, 17, 29, 31, 37}, nullptr, nullptr, slot_c1, ws, true, true);
  (void)Glm5NextForwardTokensGpu(dw, {3, 7, 11}, nullptr, nullptr, slot_a2, ws, true, true);
  (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, slot_b2, ws, true, true);
  (void)Glm5NextForwardTokensGpu(dw, {2, 17, 29, 31, 37}, nullptr, nullptr, slot_c2, ws, true, true);
  const auto single_a = Glm5NextForwardTokensGpu(dw, {41}, nullptr, nullptr, slot_a1, ws, true, true);
  const auto single_b = Glm5NextForwardTokensGpu(dw, {43}, nullptr, nullptr, slot_b1, ws, true, true);
  const auto single_c = Glm5NextForwardTokensGpu(dw, {47}, nullptr, nullptr, slot_c1, ws, true, true);
  const auto batch_abc = Glm5NextForwardBatchedDecodeGpu(dw, {&slot_a2, &slot_b2, &slot_c2}, {41, 43, 47}, ws, true);
  float batch_err = 0.0f;
  for (int i = 0; i < 128; ++i) {
    batch_err = std::max(batch_err, std::fabs(single_a[i] - batch_abc[i]));
    batch_err = std::max(batch_err, std::fabs(single_b[i] - batch_abc[128 + i]));
    batch_err = std::max(batch_err, std::fabs(single_c[i] - batch_abc[256 + i]));
  }
  CHECK(batch_err < 1e-4f);

  bool dup_rejected = false;
  try {
    (void)Glm5NextForwardBatchedDecodeGpu(dw, {&slot_a2, &slot_a2}, {41, 43}, ws, false);
  } catch (const std::invalid_argument&) {
    dup_rejected = true;
  }
  CHECK(dup_rejected);

  Glm5NextKdaRollbackBuffer rb(cfg);
  rb.Capture(gpu_st);
  const auto direct_step = Glm5NextForwardTokensGpu(dw, {dec_top_gpu}, nullptr, nullptr, gpu_st, ws, true, false);
  rb.Restore(gpu_st);
  (void)Glm5NextForwardTokensGpu(dw, {dec_top_gpu, mtp_prop.draft_token}, nullptr, nullptr, gpu_st, ws, false, false);
  rb.Restore(gpu_st);
  const auto replayed_step = Glm5NextForwardTokensGpu(dw, {dec_top_gpu}, nullptr, nullptr, gpu_st, ws, true, false);
  float rb_err = 0.0f;
  for (size_t i = 0; i < direct_step.size(); ++i) rb_err = std::max(rb_err, std::fabs(direct_step[i] - replayed_step[i]));
  CHECK(rb_err == 0.0f);

  // H1 + H2 regression: EOS-truncated spec=3 draft chain (k=1 accepted out of 3 proposed) must reset mtp_warmed_pos
  // to saved_pos + 1 (not stale saved_pos + 2) so the subsequent Step warms saved_pos + 1 cleanly!
  {
    const int saved_pos = gpu_st.pos;
    rb.Capture(gpu_st);
    const std::vector<int> chain = Glm5NextProposeMtpDraftChainGpu(dw, gpu_st, dec_top_gpu, 3, ws);
    CHECK(chain.size() == 3u);
    CHECK(gpu_st.mtp_warmed_pos == saved_pos + 2);
    // Simulate EOS-truncated k=1 verify + all-accept warm.
    (void)Glm5NextForwardTokensGpu(dw, {dec_top_gpu, chain[0]}, nullptr, nullptr, gpu_st, ws, false, false);
    int anchor = -1;
    if (rb.save_mtp_idx) {
      rb.RestoreMtpIdxAndPrevHidden(gpu_st, ws.prev_last_hidden);
      anchor = dec_top_gpu;
    }
    Glm5NextWarmAcceptedMtpBatchGpu(dw, gpu_st, &chain[0], 1, saved_pos, ws, nullptr, anchor);
    CHECK(gpu_st.mtp_warmed_pos == saved_pos + 1);
    // Subsequent Step at pos = saved_pos + 2 must warm MTP position saved_pos + 1.
    (void)Glm5NextForwardTokensGpu(dw, {chain[1]}, nullptr, nullptr, gpu_st, ws, true, true);
    CHECK(gpu_st.mtp_warmed_pos == saved_pos + 2);
    rb.Restore(gpu_st);
  }

  // 4c. Phase 4 Review C1 + H2 regressions:
  //     (a) C1: T=40 (>= 32) full end-to-end prefill exercises Glm5NextKdaLogDecayKernel across ALL KDA heads & tokens
  //         plus LaunchLinearF16Fast WMMA, verified against HostTextForward logits & argmax!
  //     (b) H2: B=3 identical-token batched decode guarantees cnt == 3 in every MoE dedup bucket (dispatches <K, 4>
  //         requiring 4-row dynamic LDS) and matches single-slot decode bit-near-exactly!
  {
    Glm5NextDeviceWorkspace ws40(cfg, 48, 64, /*max_kda_rank=*/32, /*max_logit_r=*/4);
    Glm5NextDeviceState st40(cfg, 64);
    HostState cpu40;
    cpu40.kda_conv.assign(3 * 384, 0.0f);
    cpu40.kda_s.assign(2 * 64 * 64, 0.0f);
    cpu40.mla_fp8.assign(64 * 128, 0);
    cpu40.mla_sc.assign(64, 0.0f);
    cpu40.idx_k.assign(64 * 64, 0.0f);
    cpu40.idx_g.assign(64 * 64, 0.0f);
    cpu40.mtp_mla_fp8.assign(64 * 128, 0);
    cpu40.mtp_mla_sc.assign(64, 0.0f);
    std::vector<int> prompt40(40);
    for (int i = 0; i < 40; ++i) prompt40[static_cast<size_t>(i)] = 3 + ((i * 7) % 100);
    const auto pf40_cpu = HostTextForward(ck, cfg, prompt40, nullptr, cpu40);
    const auto pf40_gpu = Glm5NextForwardTokensGpu(dw, prompt40, nullptr, nullptr, st40, ws40, true, false);
    float pf40_err = 0.0f;
    int top40_cpu = 0, top40_gpu = 0;
    for (int i = 0; i < 128; ++i) {
      pf40_err = std::max(pf40_err, std::fabs(pf40_cpu[i] - pf40_gpu[i]));
      if (pf40_cpu[i] > pf40_cpu[top40_cpu]) top40_cpu = i;
      if (pf40_gpu[i] > pf40_gpu[top40_gpu]) top40_gpu = i;
    }
    CHECK(pf40_err < 3.5e-2f);
    CHECK(top40_cpu == top40_gpu);

    // Check KDA state parity across ALL heads (head 0 AND head 1!) after T=40 prefill.
    std::vector<uint16_t> kda_s_bf16(2 * 64 * 64);
    HIP_OK(hipMemcpy(kda_s_bf16.data(), st40.kda[0].recurrent_state_bf16, kda_s_bf16.size() * sizeof(uint16_t),
                     hipMemcpyDeviceToHost));
    float kda40_s_err = 0.0f;
    for (size_t i = 0; i < kda_s_bf16.size(); ++i) {
      const uint32_t u = static_cast<uint32_t>(kda_s_bf16[i]) << 16;
      float f = 0.0f;
      std::memcpy(&f, &u, sizeof(f));
      kda40_s_err = std::max(kda40_s_err, std::fabs(f - cpu40.kda_s[i]));
    }
    CHECK(kda40_s_err < 2.5e-2f);

    // H2: tc == 3 with all 3 tokens sharing identical experts (cnt == 3 -> <K, 4> dedup path).
    Glm5NextDeviceState d_ref(cfg, 64), d0(cfg, 64), d1(cfg, 64), d2(cfg, 64);
    (void)Glm5NextForwardTokensGpu(dw, {3, 7, 11}, nullptr, nullptr, d_ref, ws40, true, false);
    (void)Glm5NextForwardTokensGpu(dw, {3, 7, 11}, nullptr, nullptr, d0, ws40, true, false);
    (void)Glm5NextForwardTokensGpu(dw, {3, 7, 11}, nullptr, nullptr, d1, ws40, true, false);
    (void)Glm5NextForwardTokensGpu(dw, {3, 7, 11}, nullptr, nullptr, d2, ws40, true, false);
    const auto ref1 = Glm5NextForwardTokensGpu(dw, {41}, nullptr, nullptr, d_ref, ws40, true, false);
    const auto dup3 = Glm5NextForwardBatchedDecodeGpu(dw, {&d0, &d1, &d2}, {41, 41, 41}, ws40, false);
    float dup3_err = 0.0f;
    for (int s = 0; s < 3; ++s) {
      for (int i = 0; i < 128; ++i) {
        dup3_err = std::max(dup3_err, std::fabs(ref1[i] - dup3[static_cast<size_t>(s) * 128u + static_cast<size_t>(i)]));
      }
    }
    CHECK(dup3_err < 1e-4f);

    // Phase 6 Review M5 regression: Glm5NextProposeMtpDraftBatchChainGpu rejects B > ws.max_logit_rows cleanly!
    {
      Glm5NextDeviceState e0(cfg, 64), e1(cfg, 64), e2(cfg, 64), e3(cfg, 64), e4(cfg, 64);
      bool b_rejected = false;
      try {
        (void)Glm5NextProposeMtpDraftBatchChainGpu(dw, {&e0, &e1, &e2, &e3, &e4}, {3, 3, 3, 3, 3}, 1, ws40);
      } catch (const std::invalid_argument&) {
        b_rejected = true;
      }
      CHECK(b_rejected);
    }

    // Phase 6 Review H4 regression: k == 2 EXL3 MoE expert with T = 40 >= 16 falls through path 3a into path 3b
    // without overflowing FP32 ws.moe_part_g/u/d (max_r=64 -> moe_fp32_part_tk_cap = 32*K < 40*K)!
    {
      Glm5NextDeviceWorkspace ws_h4(cfg, 64, 64, /*max_kda_rank=*/32, /*max_logit_r=*/4);
      // Create a k=2 EXL3 expert clone of layer 1's MoE (all_wmma == false -> forces path 3b for T = 40 >= 16!).
      const int T_h4 = 40;
      const int H = cfg.geom.hidden_size;
      const int I = cfg.geom.moe_intermediate_size;
      const int E = cfg.geom.n_routed_experts;
      const size_t t_gu = static_cast<size_t>((I / 16) * (H / 16) * 16);  // K=2: 8*2 = 16 dwords/tile
      const size_t t_dn = static_cast<size_t>((H / 16) * (I / 16) * 16);
      std::vector<uint32_t> h_tgu(t_gu, 0x12345678u), h_tdn(t_dn, 0x87654321u);
      std::vector<__half> h_su_h(H, __float2half(0.25f)), h_sv_i(I, __float2half(0.25f));
      uint32_t* d_tgu = nullptr;
      uint32_t* d_tdn = nullptr;
      __half* d_suh = nullptr;
      __half* d_svi = nullptr;
      Glm5NextDeviceExpert* d_exps_k2 = nullptr;
      float* d_in_h4 = nullptr;
      float* d_out_h4_batch = nullptr;
      float* d_out_h4_ref = nullptr;
      HIP_OK(hipMalloc(&d_tgu, t_gu * sizeof(uint32_t)));
      HIP_OK(hipMalloc(&d_tdn, t_dn * sizeof(uint32_t)));
      HIP_OK(hipMalloc(&d_suh, size_t(H) * sizeof(__half)));
      HIP_OK(hipMalloc(&d_svi, size_t(I) * sizeof(__half)));
      HIP_OK(hipMalloc(&d_exps_k2, size_t(E) * sizeof(Glm5NextDeviceExpert)));
      HIP_OK(hipMalloc(&d_in_h4, size_t(T_h4 * H) * sizeof(float)));
      HIP_OK(hipMalloc(&d_out_h4_batch, size_t(T_h4 * H) * sizeof(float)));
      HIP_OK(hipMalloc(&d_out_h4_ref, size_t(T_h4 * H) * sizeof(float)));
      HIP_OK(hipMemcpy(d_tgu, h_tgu.data(), t_gu * sizeof(uint32_t), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(d_tdn, h_tdn.data(), t_dn * sizeof(uint32_t), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(d_suh, h_su_h.data(), size_t(H) * sizeof(__half), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(d_svi, h_sv_i.data(), size_t(I) * sizeof(__half), hipMemcpyHostToDevice));
      std::vector<float> h_in(size_t(T_h4 * H));
      for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = 0.05f * std::sin(float(i) * 0.13f);
      HIP_OK(hipMemcpy(d_in_h4, h_in.data(), h_in.size() * sizeof(float), hipMemcpyHostToDevice));

      Glm5NextDeviceMoeWeights moe_k2 = dw.layers[1].moe;
      moe_k2.has_int_experts = true;
      moe_k2.has_half_experts = false;
      for (int e = 0; e < E; ++e) {
        moe_k2.experts[static_cast<size_t>(e)].gate = Glm5NextLinearRef{H, I, 2, d_tgu, d_suh, d_svi, nullptr, nullptr};
        moe_k2.experts[static_cast<size_t>(e)].up = Glm5NextLinearRef{H, I, 2, d_tgu, d_suh, d_svi, nullptr, nullptr};
        moe_k2.experts[static_cast<size_t>(e)].down = Glm5NextLinearRef{I, H, 2, d_tdn, d_svi, d_suh, nullptr, nullptr};
      }
      HIP_OK(hipMemcpy(d_exps_k2, moe_k2.experts.data(), size_t(E) * sizeof(Glm5NextDeviceExpert), hipMemcpyHostToDevice));
      moe_k2.d_experts = d_exps_k2;

      // Exercise BOTH exact_decode=true (forces path 3b FP32 chunking guard for T_h4=40 > moe_fp32_part_tk_cap=32*K!)
      // AND exact_decode=false (now unlocked K=2 token-grouped WMMA path 3a!).
      detail::RunMoeSublayerGpu(cfg.geom, moe_k2, d_in_h4, T_h4, d_out_h4_batch, ws_h4, nullptr, /*exact_decode=*/true);
      for (int t = 0; t < T_h4; ++t) {
        detail::RunMoeSublayerGpu(cfg.geom, moe_k2, d_in_h4 + size_t(t) * H, 1, d_out_h4_ref + size_t(t) * H, ws_h4, nullptr, /*exact_decode=*/true);
      }
      HIP_OK(hipDeviceSynchronize());
      std::vector<float> ob(size_t(T_h4 * H)), oref(size_t(T_h4 * H));
      HIP_OK(hipMemcpy(ob.data(), d_out_h4_batch, ob.size() * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(oref.data(), d_out_h4_ref, oref.size() * sizeof(float), hipMemcpyDeviceToHost));
      float h4_err = 0.0f;
      for (size_t i = 0; i < ob.size(); ++i) h4_err = std::max(h4_err, std::fabs(ob[i] - oref[i]));
      CHECK(h4_err < 1e-4f);

      detail::RunMoeSublayerGpu(cfg.geom, moe_k2, d_in_h4, T_h4, d_out_h4_batch, ws_h4, nullptr, /*exact_decode=*/false);
      HIP_OK(hipDeviceSynchronize());
      HIP_OK(hipMemcpy(ob.data(), d_out_h4_batch, ob.size() * sizeof(float), hipMemcpyDeviceToHost));
      float h4_wmma_err = 0.0f;
      for (size_t i = 0; i < ob.size(); ++i) h4_wmma_err = std::max(h4_wmma_err, std::fabs(ob[i] - oref[i]));
      CHECK(h4_wmma_err < 1.5e-2f);

      (void)hipFree(d_tgu); (void)hipFree(d_tdn); (void)hipFree(d_suh); (void)hipFree(d_svi);
      (void)hipFree(d_exps_k2); (void)hipFree(d_in_h4); (void)hipFree(d_out_h4_batch); (void)hipFree(d_out_h4_ref);
    }

    // Phase 6 Review C2 C++ regression: Glm5NextWarmMtpFromLastHiddenGpu warms mtp_mla[0] at saved_pos - 1 cleanly.
    {
      Glm5NextDeviceState s_warm(cfg, 32), s_ref(cfg, 32);
      (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, s_warm, ws40, true, true);
      (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, s_ref, ws40, true, true);
      CHECK(s_warm.mtp_warmed_pos == 3 && s_ref.mtp_warmed_pos == 3);
      // Warm position 3 from last_hidden + token 29 (matching k==0 VerifyStep pre-warm) vs Step({29}) with warm_mtp=true!
      Glm5NextWarmMtpFromLastHiddenGpu(dw, s_warm, 29, 3, ws40, nullptr);
      CHECK(s_warm.mtp_warmed_pos == 4);
      (void)Glm5NextForwardTokensGpu(dw, {29}, nullptr, nullptr, s_warm, ws40, true, false);
      (void)Glm5NextForwardTokensGpu(dw, {29}, nullptr, nullptr, s_ref, ws40, true, true);
      CHECK(s_ref.mtp_warmed_pos == 4);
      const auto d_warm = Glm5NextProposeMtpDraftGpu(dw, s_warm, 31, ws40);
      const auto d_ref = Glm5NextProposeMtpDraftGpu(dw, s_ref, 31, ws40);
      CHECK(d_warm.draft_token == d_ref.draft_token);
      float w_err = 0.0f;
      for (size_t i = 0; i < d_warm.logits.size(); ++i) w_err = std::max(w_err, std::fabs(d_warm.logits[i] - d_ref.logits[i]));
      CHECK(w_err < 1e-5f);
    }

    // Phase 6 Review C1 end-to-end: pos0 = 4 (pos0 % kpool == 0), slot_ctx < ws_max_ctx, RestoreVerifyStep(0)
    // must preserve idx_kpool_bf16[0] and idx_kpool_bf16[1] bit-for-bit!
    {
      Glm5NextDeviceState st_ar(cfg, 12), st_sp(cfg, 12);
      Glm5NextKdaRollbackBuffer rb_c1(cfg);
      const auto p4_ar = Glm5NextForwardTokensGpu(dw, {3, 7, 11, 13}, nullptr, nullptr, st_ar, ws40, true, true);
      const auto p4_sp = Glm5NextForwardTokensGpu(dw, {3, 7, 11, 13}, nullptr, nullptr, st_sp, ws40, true, true);
      CHECK(st_sp.pos == 4);
      rb_c1.Capture(st_sp);
      const auto s1_ar = Glm5NextForwardTokensGpu(dw, {17}, nullptr, nullptr, st_ar, ws40, true, true);
      (void)Glm5NextForwardTokensGpu(dw, {17, 99, 100}, nullptr, nullptr, st_sp, ws40, false, false, nullptr, &rb_c1);
      rb_c1.RestoreVerifyStep(0, st_sp, ws40.mtp_trunk_h, nullptr);
      HIP_OK(hipDeviceSynchronize());
      std::vector<uint16_t> kp_ar(3 * 64), kp_sp(3 * 64);
      HIP_OK(hipMemcpy(kp_ar.data(), st_ar.mla[1].idx_kpool_bf16, kp_ar.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(kp_sp.data(), st_sp.mla[1].idx_kpool_bf16, kp_sp.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
      CHECK(kp_ar == kp_sp);
      const auto s2_ar = Glm5NextForwardTokensGpu(dw, {23}, nullptr, nullptr, st_ar, ws40, true, true);
      const auto s2_sp = Glm5NextForwardTokensGpu(dw, {23}, nullptr, nullptr, st_sp, ws40, true, true);
      CHECK(s2_ar == s2_sp);
      (void)p4_ar; (void)p4_sp; (void)s1_ar;
    }

    // Phase 6 Review L7 regression: Glm5NextArgmaxRowsKernel must handle logits < -1e38f (-INFINITY sentinel).
    {
      const std::vector<float> h_log = {-3.0e38f, -2.0e38f, -3.4e38f, -2.5e38f};
      float* d_log = nullptr;
      int* d_out = nullptr;
      HIP_OK(hipMalloc(&d_log, h_log.size() * sizeof(float)));
      HIP_OK(hipMalloc(&d_out, sizeof(int)));
      HIP_OK(hipMemcpy(d_log, h_log.data(), h_log.size() * sizeof(float), hipMemcpyHostToDevice));
      hipLaunchKernelGGL(Glm5NextArgmaxRowsKernel, dim3(1), dim3(256), 0, nullptr, d_log, 1, 4, d_out);
      int out_id = -1;
      HIP_OK(hipMemcpy(&out_id, d_out, sizeof(int), hipMemcpyDeviceToHost));
      CHECK(out_id == 1);
      (void)hipFree(d_log);
      (void)hipFree(d_out);
    }

    // Phase 6 Review L8 regression: Glm5NextStoreFused128<RM, true> must preserve NaN (not clamp to -65504).
    {
      const int I = 128, O = 128;
      std::vector<uint32_t> tiles(static_cast<size_t>((O / 16) * (I / 16) * 20), 0u);
      std::vector<__half> suh(I, __float2half(1.0f));
      std::vector<__half> svh(O, __float2half(std::numeric_limits<float>::quiet_NaN()));
      std::vector<__half> xh(static_cast<size_t>(16 * I), __float2half(1.0f));
      uint32_t* d_tiles = nullptr;
      __half *d_suh = nullptr, *d_svh = nullptr, *d_xh = nullptr, *d_out = nullptr;
      Glm5NextDeviceExpert* d_exps = nullptr;
      Glm5NextMoeWmmaTask* d_tasks = nullptr;
      int* d_cnt = nullptr;
      HIP_OK(hipMalloc(&d_tiles, tiles.size() * sizeof(uint32_t)));
      HIP_OK(hipMalloc(&d_suh, suh.size() * sizeof(__half)));
      HIP_OK(hipMalloc(&d_svh, svh.size() * sizeof(__half)));
      HIP_OK(hipMalloc(&d_xh, xh.size() * sizeof(__half)));
      HIP_OK(hipMalloc(&d_out, size_t(16 * O) * sizeof(__half)));
      HIP_OK(hipMalloc(&d_exps, sizeof(Glm5NextDeviceExpert)));
      HIP_OK(hipMalloc(&d_tasks, sizeof(Glm5NextMoeWmmaTask)));
      HIP_OK(hipMalloc(&d_cnt, sizeof(int)));
      HIP_OK(hipMemcpy(d_tiles, tiles.data(), tiles.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(d_suh, suh.data(), suh.size() * sizeof(__half), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(d_svh, svh.data(), svh.size() * sizeof(__half), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(d_xh, xh.data(), xh.size() * sizeof(__half), hipMemcpyHostToDevice));
      Glm5NextDeviceExpert h_exp{};
      h_exp.gate = Glm5NextLinearRef{I, O, 25, d_tiles, d_suh, d_svh, nullptr, nullptr};
      h_exp.up = h_exp.gate;
      h_exp.down = h_exp.gate;
      HIP_OK(hipMemcpy(d_exps, &h_exp, sizeof(h_exp), hipMemcpyHostToDevice));
      Glm5NextMoeWmmaTask task{0, 0, 16, 0, 0};
      HIP_OK(hipMemcpy(d_tasks, &task, sizeof(task), hipMemcpyHostToDevice));
      int one = 1;
      HIP_OK(hipMemcpy(d_cnt, &one, sizeof(int), hipMemcpyHostToDevice));
      hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf4W64Kernel, dim3(1), dim3(128), 0, nullptr,
                         d_exps, d_tasks, d_cnt, d_xh, d_out, I, O, 0);
      __half out0 = __float2half(0.0f);
      HIP_OK(hipMemcpy(&out0, d_out, sizeof(__half), hipMemcpyDeviceToHost));
      CHECK(std::isnan(__half2float(out0)));
      // The pipelined tail must preserve NaNs through the clamped half conversion.
      std::vector<__half> xh80(static_cast<size_t>(80 * I), __float2half(1.0f));
      __half *d_xh80 = nullptr, *d_out80 = nullptr;
      HIP_OK(hipMalloc(&d_xh80, xh80.size() * sizeof(__half)));
      HIP_OK(hipMalloc(&d_out80, size_t(80 * O) * sizeof(__half)));
      HIP_OK(hipMemcpy(d_xh80, xh80.data(), xh80.size() * sizeof(__half), hipMemcpyHostToDevice));
      Glm5NextMoeWmmaTask task80{0, 0, 80, 0, 0};
      HIP_OK(hipMemcpy(d_tasks, &task80, sizeof(task80), hipMemcpyHostToDevice));
      hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf8W128Kernel, dim3(1), dim3(256), 0, nullptr,
                         d_exps, d_tasks, d_cnt, d_xh80, d_out80, I, O, 0);
      __half out80 = __float2half(0.0f);
      HIP_OK(hipMemcpy(&out80, d_out80, sizeof(__half), hipMemcpyDeviceToHost));
      CHECK(std::isnan(__half2float(out80)));
      (void)hipFree(d_xh80); (void)hipFree(d_out80);
      (void)hipFree(d_tiles); (void)hipFree(d_suh); (void)hipFree(d_svh); (void)hipFree(d_xh);
      (void)hipFree(d_out); (void)hipFree(d_exps); (void)hipFree(d_tasks); (void)hipFree(d_cnt);
    }
  }

  // 5. Optional live dlopen(libcrucible_glm5next.so) batch-v1 streaming check (when plugin .so path passed as argv[1]).
  if (argc >= 2) {
    const fs::path img_path = tmp / "sample_8x8.rgb";
    {
      std::ofstream f(img_path, std::ios::binary);
      f.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    }
    // Verify uppercase hex digest normalization (M2).
    std::string digest = Sha256Image(8, 8, rgb);
    for (char& ch : digest) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));

    void* handle = ::dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    CHECK(handle != nullptr);
    if (handle) {
      auto entry = reinterpret_cast<crucible_plugin_v1_fn>(::dlsym(handle, CRUCIBLE_PLUGIN_ENTRY_SYMBOL));
      CHECK(entry != nullptr);
      crucible_plugin_v1_t p{};
      p.struct_size = sizeof(p);
      CHECK(entry(&p) == CRUCIBLE_OK);

      CheckPrefixReplay(p, ckpt_dir, "1", img_path, digest);
      CheckPrefixReplay(p, ckpt_dir, "0", img_path, digest);
      CheckPrefixReplay(p, ckpt_dir, "1", img_path, digest, true);

      const char* args[] = {"--ctx", "64", "--streams", "4", "--prefill", "16", "--vision", "1"};
      const std::string ckpt_s = ckpt_dir.string();
      crucible_serve_cfg_t scfg{};
      scfg.struct_size = sizeof(scfg);
      scfg.checkpoint = ckpt_s.c_str();
      scfg.args = args;
      scfg.n_args = 8;
      std::vector<std::string> lines;
      crucible_serve_t* srv = nullptr;
      int32_t exit_code = -1;
      // Validate switches before weight upload, even when exact mode disables the optimization.
      const char* raw = std::getenv("CRUCIBLE_HEAD_SCREEN");
      const bool had_screen = raw != nullptr;
      const std::string prior = raw ? raw : "";
      CHECK(setenv("CRUCIBLE_HEAD_SCREEN", "invalid", 1) == 0);
      crucible_engine_t* invalid = nullptr;
      const crucible_load_cfg_t bad{sizeof(bad), scfg.checkpoint, 64, 16, -1, 0};
      CHECK(p.engine_load(&bad, &invalid) == CRUCIBLE_E_CONFIG);
      CHECK(invalid == nullptr);
      CHECK(p.serve_start(&scfg, &CollectLine, &lines, &srv, &exit_code) == CRUCIBLE_E_CONFIG);
      CHECK(srv == nullptr && exit_code == 2);
      CHECK((had_screen ? setenv("CRUCIBLE_HEAD_SCREEN", prior.c_str(), 1) : unsetenv("CRUCIBLE_HEAD_SCREEN")) == 0);
      lines.clear();
      [&]() {
      const int32_t start_rc = p.serve_start(&scfg, &CollectLine, &lines, &srv, &exit_code);
      if (start_rc != CRUCIBLE_OK || srv == nullptr) {
        std::fprintf(stderr, "FAIL serve_start rc=%d exit=%d\n", start_rc, exit_code);
        ++g_failures;
        return;
      }
      if (lines.empty()) {
        std::fprintf(stderr, "FAIL serve_start emitted no ready event\n");
        ++g_failures;
      } else {
        CHECK(lines[0].find("\"event\":\"ready\"") != std::string::npos);
      }

      const std::string open_cmd =
          std::string(R"({"op":"open","request_id":1,"request":{"ids":[3,7,125,11,17,23,29,31,37,41,43,47,53,59,61,67,71,73],"max_tokens":4,"spec":1,"temperature":0.0,"images":[{"offset":2,"height":8,"width":8,"digest":")") +
          digest + R"(","path":")" + img_path.string() + R"("}]}})";
      CHECK(p.serve_command(srv, open_cmd.data(), open_cmd.size()) == CRUCIBLE_OK);
      const std::string open2 = R"({"op":"open","request_id":2,"request":{"ids":[5,13,19,23],"max_tokens":3,"temperature":0.0}})";
      CHECK(p.serve_command(srv, open2.data(), open2.size()) == CRUCIBLE_OK);
      const std::string pf_cmd = R"({"op":"prefill","request_id":1})";
      CHECK(p.serve_command(srv, pf_cmd.data(), pf_cmd.size()) == CRUCIBLE_OK);
      if (!lines.empty()) {
        CHECK(lines.back().find(R"("cursor":16,)") != std::string::npos);
      } else {
        std::fprintf(stderr, "FAIL prefill emitted no progress event for cursor 16\n");
        ++g_failures;
      }
      const std::string pf2_cmd = R"({"op":"prefill","request_id":2})";
      CHECK(p.serve_command(srv, pf2_cmd.data(), pf2_cmd.size()) == CRUCIBLE_OK);
      CHECK(p.serve_command(srv, pf_cmd.data(), pf_cmd.size()) == CRUCIBLE_OK);
      if (!lines.empty()) {
        CHECK(lines.back().find(R"("cursor":18,)") != std::string::npos);
      } else {
        std::fprintf(stderr, "FAIL prefill emitted no progress event for cursor 18\n");
        ++g_failures;
      }
      // Exercise live batched multi-slot concurrent decode (request_ids: [1, 2]) + verify_step!
      const std::string st_batch = R"({"op":"step","request_ids":[1,2]})";
      CHECK(p.serve_command(srv, st_batch.data(), st_batch.size()) == CRUCIBLE_OK);
      const std::string vs_cmd = R"({"op":"verify_step","request_ids":[1]})";
      CHECK(p.serve_command(srv, vs_cmd.data(), vs_cmd.size()) == CRUCIBLE_OK);
      const std::string st_cmd = R"({"op":"step","request_ids":[2]})";
      CHECK(p.serve_command(srv, st_cmd.data(), st_cmd.size()) == CRUCIBLE_OK);
      const std::string cl1_cmd = R"({"op":"close","request_id":1})";
      CHECK(p.serve_command(srv, cl1_cmd.data(), cl1_cmd.size()) == CRUCIBLE_OK);

      // Multi-step MTP spec=3 vs pure AR spec=0 bit-exactness check (spans kpool=4 block boundary!).
      auto run_seq = [&](int req_id, int spec_depth, const std::string& sampling = R"("temperature":0.0)") {
        const std::string op_open =
            std::string(R"({"op":"open","request_id":)") + std::to_string(req_id) +
            R"(,"request":{"ids":[5,13,19,23,29],"max_tokens":8,"spec":)" + std::to_string(spec_depth) +
            "," + sampling + "}}";
        const size_t before = lines.size();
        CHECK(p.serve_command(srv, op_open.data(), op_open.size()) == CRUCIBLE_OK);
        const std::string op_pf = std::string(R"({"op":"prefill","request_id":)") + std::to_string(req_id) + "}";
        CHECK(p.serve_command(srv, op_pf.data(), op_pf.size()) == CRUCIBLE_OK);
        std::vector<int> toks;
        bool finished = false;
        auto drain = [&](size_t from) {
          for (size_t idx = from; idx < lines.size(); ++idx) {
            const auto& ln = lines[idx];
            if (ln.find("\"event\":\"token\"") != std::string::npos) {
              const size_t pos_id = ln.find("\"id\":");
              if (pos_id != std::string::npos) toks.push_back(std::atoi(ln.c_str() + pos_id + 5));
            } else if (ln.find("\"event\":\"done\"") != std::string::npos) {
              finished = true;
            }
          }
        };
        drain(before);
        for (int iter = 0; !finished && iter < 16; ++iter) {
          const size_t mark = lines.size();
          const std::string op_step = (spec_depth > 0)
                                          ? (std::string(R"({"op":"verify_step","request_ids":[)") +
                                             std::to_string(req_id) + "]}")
                                          : (std::string(R"({"op":"step","request_ids":[)") +
                                             std::to_string(req_id) + "]}");
          CHECK(p.serve_command(srv, op_step.data(), op_step.size()) == CRUCIBLE_OK);
          drain(mark);
        }
        CHECK(finished);
        return toks;
      };
      const std::vector<int> ar_toks = run_seq(10, 0);
      const std::vector<int> spec3_toks = run_seq(11, 3);
      CHECK(ar_toks.size() == 8u && ar_toks == spec3_toks);

      // Phase 6 Review C2 regression: mixed 2-slot VerifyStep where slot B has k == 0 (both spec=0 AND EOS-at-draft-0)
      // must warm slot B's mtp_mla[0] at saved_pos - 1 and produce bit-exact tokens!
      {
        auto open_pf = [&](int rid, const char* req_json) -> std::vector<int> {
          const size_t b0 = lines.size();
          const std::string op = std::string(R"({"op":"open","request_id":)") + std::to_string(rid) +
                                 R"(,"request":)" + req_json + "}";
          CHECK(p.serve_command(srv, op.data(), op.size()) == CRUCIBLE_OK);
          const std::string pf = std::string(R"({"op":"prefill","request_id":)") + std::to_string(rid) + "}";
          CHECK(p.serve_command(srv, pf.data(), pf.size()) == CRUCIBLE_OK);
          std::vector<int> t;
          for (size_t i = b0; i < lines.size(); ++i) {
            CHECK(lines[i].find("\"event\":\"error\"") == std::string::npos);
            if (lines[i].find("\"event\":\"token\"") != std::string::npos) {
              const size_t q = lines[i].find("\"id\":");
              if (q != std::string::npos) t.push_back(std::atoi(lines[i].c_str() + q + 5));
            }
          }
          return t;
        };
        auto step_ids = [&](const std::string& op_name, const std::vector<int>& rids,
                            std::vector<std::vector<int>>& out_toks, std::vector<bool>& done_flags) {
          const size_t b0 = lines.size();
          std::string cmd = std::string(R"({"op":")") + op_name + R"(","request_ids":[)";
          for (size_t i = 0; i < rids.size(); ++i) {
            if (i) cmd += ",";
            cmd += std::to_string(rids[i]);
          }
          cmd += "]}";
          CHECK(p.serve_command(srv, cmd.data(), cmd.size()) == CRUCIBLE_OK);
          for (size_t i = b0; i < lines.size(); ++i) {
            CHECK(lines[i].find("\"event\":\"error\"") == std::string::npos);
            const size_t rp = lines[i].find("\"request_id\":");
            if (rp == std::string::npos) continue;
            const int rid = std::atoi(lines[i].c_str() + rp + 13);
            int idx = -1;
            for (size_t k = 0; k < rids.size(); ++k) {
              if (rids[k] == rid) idx = static_cast<int>(k);
            }
            if (idx < 0) continue;
            if (lines[i].find("\"event\":\"token\"") != std::string::npos) {
              const size_t q = lines[i].find("\"id\":");
              if (q != std::string::npos) out_toks[static_cast<size_t>(idx)].push_back(std::atoi(lines[i].c_str() + q + 5));
            } else if (lines[i].find("\"event\":\"done\"") != std::string::npos) {
              done_flags[static_cast<size_t>(idx)] = true;
            }
          }
        };

        // Penalized rows need full logits. Unpenalized top-k rows can share a batch with greedy argmaxes.
        for (int base : {40, 44}) {
          const std::string sampled = base == 40
              ? R"("temperature":1.0,"top_p":0.95,"top_k":3,"seed":39,"frequency_penalty":0.4,"stop_ids":[])"
              : R"("temperature":1.0,"top_p":0.95,"top_k":3,"seed":39,"stop_ids":[])";
          const auto sampled_ar = run_seq(base, 0, sampled);
          CHECK(sampled_ar.size() == 8 && run_seq(base + 1, 3, sampled) == sampled_ar);
          const auto request = R"({"ids":[5,13,19,23,29],"max_tokens":8,"spec":3,)" + sampled + "}";
          auto sampled_out = open_pf(base + 2, request.c_str());
          auto greedy_out = open_pf(base + 3, R"({"ids":[5,13,19,23,29],"max_tokens":8,"spec":3,"temperature":0.0})");
          bool sample_done = false, greedy_done = false;
          for (int iter = 0; iter < 8 && (!sample_done || !greedy_done); ++iter) {
            std::vector<int> active;
            if (!greedy_done) active.push_back(base + 3);
            if (!sample_done) active.push_back(base + 2);
            std::vector<std::vector<int>> tokens(active.size());
            std::vector<bool> done(active.size());
            step_ids("verify_step", active, tokens, done);
            for (size_t i = 0; i < active.size(); ++i) {
              auto& out = active[i] == base + 2 ? sampled_out : greedy_out;
              out.insert(out.end(), tokens[i].begin(), tokens[i].end());
              (active[i] == base + 2 ? sample_done : greedy_done) = done[i];
            }
          }
          CHECK(sample_done && greedy_done && sampled_out == sampled_ar && greedy_out == ar_toks);
        }

        // Case C2a: slot 20 (spec=2) + slot 21 (spec=0 -> k==0 inside VerifyStep).
        std::vector<std::vector<int>> t2a(2);
        std::vector<bool> d2a(2, false);
        t2a[0] = open_pf(20, R"({"ids":[5,13,19,23,29],"max_tokens":8,"spec":2,"temperature":0.0})");
        t2a[1] = open_pf(21, R"({"ids":[5,13,19,23,29],"max_tokens":8,"spec":0,"temperature":0.0})");
        for (int it = 0; it < 16 && (!d2a[0] || !d2a[1]); ++it) {
          std::vector<int> act;
          if (!d2a[0]) act.push_back(20);
          if (!d2a[1]) act.push_back(21);
          std::vector<std::vector<int>> tmp_t(act.size());
          std::vector<bool> tmp_d(act.size(), false);
          step_ids("verify_step", act, tmp_t, tmp_d);
          for (size_t k = 0; k < act.size(); ++k) {
            const int slot = (act[k] == 20) ? 0 : 1;
            t2a[slot].insert(t2a[slot].end(), tmp_t[k].begin(), tmp_t[k].end());
            if (tmp_d[k]) d2a[slot] = true;
          }
        }
        CHECK(d2a[0] && d2a[1] && t2a[0] == ar_toks && t2a[1] == ar_toks);

        // Case C2b: slot 22 (spec=2) + slot 23 (spec=2 with stop_ids=[ar_toks[1]] forcing EOS-at-draft-0 -> k==0!).
        // Even with stop_ids matching draft-0 (assuming draft-0 matches or forcing a known stop id), verify exactness!
        std::vector<std::vector<int>> t2b(2);
        std::vector<bool> d2b(2, false);
        t2b[0] = open_pf(22, R"({"ids":[5,13,19,23,29],"max_tokens":8,"spec":2,"temperature":0.0})");
        const std::string stop_req =
            std::string(R"({"ids":[5,13,19,23,29],"max_tokens":8,"spec":2,"temperature":0.0,"stop_ids":[)") +
            std::to_string(mtp_prop.draft_token) + "]}";
        t2b[1] = open_pf(23, stop_req.c_str());
        for (int it = 0; it < 16 && (!d2b[0] || !d2b[1]); ++it) {
          std::vector<int> act;
          if (!d2b[0]) act.push_back(22);
          if (!d2b[1]) act.push_back(23);
          std::vector<std::vector<int>> tmp_t(act.size());
          std::vector<bool> tmp_d(act.size(), false);
          step_ids("verify_step", act, tmp_t, tmp_d);
          for (size_t k = 0; k < act.size(); ++k) {
            const int slot = (act[k] == 22) ? 0 : 1;
            t2b[slot].insert(t2b[slot].end(), tmp_t[k].begin(), tmp_t[k].end());
            if (tmp_d[k]) d2b[slot] = true;
          }
        }
        CHECK(d2b[0] && d2b[1] && t2b[0] == ar_toks);
        for (size_t i = 0; i < t2b[1].size(); ++i) CHECK(t2b[1][i] == ar_toks[i]);

        // ISM-01 regression: mixed spec=2 + spec=0 concurrent batch `step` isolates warm_mask per slot,
        // keeping spec=2 warmed for subsequent verify_step and spec=0 bit-exact against solo AR.
        {
          std::vector<std::vector<int>> t_mix(2);
          std::vector<bool> d_mix(2, false);
          t_mix[0] = open_pf(24, R"({"ids":[5,13,19,23,29],"max_tokens":8,"spec":2,"temperature":0.0})");
          t_mix[1] = open_pf(25, R"({"ids":[5,13,19,23,29],"max_tokens":8,"spec":0,"temperature":0.0})");
          for (int it = 0; it < 2 && (!d_mix[0] || !d_mix[1]); ++it) {
            std::vector<int> act;
            if (!d_mix[0]) act.push_back(24);
            if (!d_mix[1]) act.push_back(25);
            std::vector<std::vector<int>> tmp_t(act.size());
            std::vector<bool> tmp_d(act.size(), false);
            step_ids("step", act, tmp_t, tmp_d);
            for (size_t k = 0; k < act.size(); ++k) {
              const int slot = (act[k] == 24) ? 0 : 1;
              t_mix[slot].insert(t_mix[slot].end(), tmp_t[k].begin(), tmp_t[k].end());
              if (tmp_d[k]) d_mix[slot] = true;
            }
          }
          for (int it = 0; it < 16 && (!d_mix[0] || !d_mix[1]); ++it) {
            if (!d_mix[0]) {
              std::vector<std::vector<int>> tmp_t(1);
              std::vector<bool> tmp_d(1, false);
              step_ids("verify_step", {24}, tmp_t, tmp_d);
              t_mix[0].insert(t_mix[0].end(), tmp_t[0].begin(), tmp_t[0].end());
              if (tmp_d[0]) d_mix[0] = true;
            }
            if (!d_mix[1]) {
              std::vector<std::vector<int>> tmp_t(1);
              std::vector<bool> tmp_d(1, false);
              step_ids("step", {25}, tmp_t, tmp_d);
              t_mix[1].insert(t_mix[1].end(), tmp_t[0].begin(), tmp_t[0].end());
              if (tmp_d[0]) d_mix[1] = true;
            }
          }
          CHECK(d_mix[0] && d_mix[1] && t_mix[0] == ar_toks && t_mix[1] == ar_toks);
        }

        // Phase 6 Review H3 regression: CONC_4 + MTP3 (B=4, spec=3 -> T_tot=16) must match single-stream AR 100% bit-exact!
        std::vector<std::vector<int>> t4(4);
        std::vector<bool> d4(4, false);
        const int rids4[4] = {30, 31, 32, 33};
        for (int b = 0; b < 4; ++b) {
          t4[b] = open_pf(rids4[b], R"({"ids":[5,13,19,23,29],"max_tokens":8,"spec":3,"temperature":0.0})");
        }
        for (int it = 0; it < 16 && !(d4[0] && d4[1] && d4[2] && d4[3]); ++it) {
          std::vector<int> act;
          for (int b = 0; b < 4; ++b) if (!d4[b]) act.push_back(rids4[b]);
          std::vector<std::vector<int>> tmp_t(act.size());
          std::vector<bool> tmp_d(act.size(), false);
          step_ids("verify_step", act, tmp_t, tmp_d);
          for (size_t k = 0; k < act.size(); ++k) {
            const int b = act[k] - 30;
            t4[b].insert(t4[b].end(), tmp_t[k].begin(), tmp_t[k].end());
            if (tmp_d[k]) d4[b] = true;
          }
        }
        for (int b = 0; b < 4; ++b) CHECK(d4[b] && t4[b] == ar_toks);
      }

      // Plan 1 regressions: zero-sync Glm5NextProposeMtpDraftChainWithProbsGpu + BatchChainWithProbsGpu +
      // Glm5NextWarmAcceptedMtpMultiSlotGpu parity vs single-slot reference!
      {
        Glm5NextDeviceState sc1(cfg, 32), sc2(cfg, 32), sb1(cfg, 32), sb2(cfg, 32);
        (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, sc1, ws, true, true);
        (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, sc2, ws, true, true);
        (void)Glm5NextForwardTokensGpu(dw, {7, 11, 17, 29}, nullptr, nullptr, sb1, ws, true, true);
        (void)Glm5NextForwardTokensGpu(dw, {7, 11, 17, 29}, nullptr, nullptr, sb2, ws, true, true);

        // Zero-sync single-slot chain with probs matches reference sequential draft tokens + valid softmax probs!
        const auto ch1 = Glm5NextProposeMtpDraftChainWithProbsGpu(dw, sc1, 31, 3, ws, true, nullptr);
        CHECK(ch1.tokens.size() == 3u && ch1.probs.size() == 3u);
        for (int j = 0; j < 3; ++j) {
          CHECK(ch1.tokens[static_cast<size_t>(j)] >= 0 && ch1.tokens[static_cast<size_t>(j)] < cfg.geom.vocab_size);
          CHECK(std::isfinite(ch1.probs[static_cast<size_t>(j)]) && ch1.probs[static_cast<size_t>(j)] > 0.0f &&
                ch1.probs[static_cast<size_t>(j)] <= 1.0f);
        }
        const auto ch_b = Glm5NextProposeMtpDraftBatchChainWithProbsGpu(
            dw, {&sc2, &sb2}, {31, 37}, 3, ws, true, nullptr);
        const auto ch_sb1 = Glm5NextProposeMtpDraftChainWithProbsGpu(dw, sb1, 37, 3, ws, true, nullptr);
        CHECK(ch_b.tokens.size() == 2u && ch_b.probs.size() == 2u);
        CHECK(ch_b.tokens[0] == ch1.tokens && ch_b.tokens[1] == ch_sb1.tokens);
        for (int j = 0; j < 3; ++j) {
          CHECK(std::fabs(ch_b.probs[0][static_cast<size_t>(j)] - ch1.probs[static_cast<size_t>(j)]) < 1e-4f);
          CHECK(std::fabs(ch_b.probs[1][static_cast<size_t>(j)] - ch_sb1.probs[static_cast<size_t>(j)]) < 1e-4f);
        }

        // Without probabilities the chain still has one (empty) row per slot, and the same tokens.
        const auto ch_np = Glm5NextProposeMtpDraftBatchChainWithProbsGpu(
            dw, {&sc2, &sb2}, {31, 37}, 3, ws, /*compute_probs=*/false, nullptr);
        CHECK(ch_np.tokens == ch_b.tokens && ch_np.probs.size() == 2u);
        CHECK(std::all_of(ch_np.probs.begin(), ch_np.probs.end(), [](const auto& row) { return row.empty(); }));

        // Batched multi-slot warm matches single-slot warm!
        Glm5NextDeviceState wm_a(cfg, 32), wm_b(cfg, 32), wr_a(cfg, 32), wr_b(cfg, 32);
        (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, wm_a, ws, true, true);
        (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, wr_a, ws, true, true);
        (void)Glm5NextForwardTokensGpu(dw, {7, 11, 17, 29}, nullptr, nullptr, wm_b, ws, true, true);
        (void)Glm5NextForwardTokensGpu(dw, {7, 11, 17, 29}, nullptr, nullptr, wr_b, ws, true, true);
        Glm5NextMtpWarmSlot sa{}, sb{};
        sa.state = &wm_a;
        sa.d_trunk_hidden = wm_a.last_hidden;
        sa.tokens = {31};
        sa.mtp_pos0 = 3;
        sb.state = &wm_b;
        sb.d_trunk_hidden = wm_b.last_hidden;
        sb.tokens = {37};
        sb.mtp_pos0 = 3;
        Glm5NextWarmAcceptedMtpMultiSlotGpu(dw, {sa, sb}, ws, nullptr, /*sync_stream=*/true);
        Glm5NextWarmMtpFromLastHiddenGpu(dw, wr_a, 31, 3, ws, nullptr);
        Glm5NextWarmMtpFromLastHiddenGpu(dw, wr_b, 37, 3, ws, nullptr);
        const auto da_m = Glm5NextProposeMtpDraftGpu(dw, wm_a, 41, ws);
        const auto da_r = Glm5NextProposeMtpDraftGpu(dw, wr_a, 41, ws);
        const auto db_m = Glm5NextProposeMtpDraftGpu(dw, wm_b, 43, ws);
        const auto db_r = Glm5NextProposeMtpDraftGpu(dw, wr_b, 43, ws);
        CHECK(da_m.draft_token == da_r.draft_token && db_m.draft_token == db_r.draft_token);
        float wm_err = 0.0f;
        for (size_t i = 0; i < da_m.logits.size(); ++i) {
          wm_err = std::max(wm_err, std::fabs(da_m.logits[i] - da_r.logits[i]));
          wm_err = std::max(wm_err, std::fabs(db_m.logits[i] - db_r.logits[i]));
        }
        CHECK(wm_err < 1e-4f);
      }

      const std::string shut = R"({"op":"shutdown"})";
      CHECK(p.serve_command(srv, shut.data(), shut.size()) == CRUCIBLE_OK);

      bool saw_opened = false, saw_pf_tok = false, saw_done = false;
      const std::string expect_tok = "\"id\":" + std::to_string(top_gpu);
      for (const auto& l : lines) {
        if (l.find("\"event\":\"opened\"") != std::string::npos) saw_opened = true;
        if (l.find("\"event\":\"token\"") != std::string::npos && l.find(expect_tok) != std::string::npos) saw_pf_tok = true;
        if (l.find("\"event\":\"done\"") != std::string::npos) saw_done = true;
      }
      CHECK(saw_opened && saw_pf_tok && saw_done);

      int32_t stop_code = -1;
      CHECK(p.serve_stop(srv, &stop_code) == CRUCIBLE_OK && stop_code == 0);
      }();

      // Phase 6 Review M5 plugin regression: 8-stream VerifyStep (max supported streams) completes cleanly!
      {
        const char* args_m5[] = {"--ctx", "32", "--streams", "8", "--prefill", "8", "--vision", "0"};
        crucible_serve_cfg_t scfg_m5{};
        scfg_m5.struct_size = sizeof(scfg_m5);
        scfg_m5.checkpoint = ckpt_s.c_str();
        scfg_m5.args = args_m5;
        scfg_m5.n_args = 8;
        std::vector<std::string> lines_m5;
        crucible_serve_t* srv_m5 = nullptr;
        int32_t ec_m5 = -1;
        const int32_t rc_m5 = p.serve_start(&scfg_m5, &CollectLine, &lines_m5, &srv_m5, &ec_m5);
        if (rc_m5 != CRUCIBLE_OK || srv_m5 == nullptr) {
          std::fprintf(stderr, "FAIL 8-stream serve_start rc=%d exit=%d\n", rc_m5, ec_m5);
          ++g_failures;
        } else {
          for (int b = 1; b <= 8; ++b) {
            const std::string op = std::string(R"({"op":"open","request_id":)") + std::to_string(b) +
                                   R"(,"request":{"ids":[5,13,19,23,29],"max_tokens":4,"spec":1,"temperature":0.0}})";
            CHECK(p.serve_command(srv_m5, op.data(), op.size()) == CRUCIBLE_OK);
            const std::string pf = std::string(R"({"op":"prefill","request_id":)") + std::to_string(b) + "}";
            CHECK(p.serve_command(srv_m5, pf.data(), pf.size()) == CRUCIBLE_OK);
          }
          const std::string vs8 = R"({"op":"verify_step","request_ids":[1,2,3,4,5,6,7,8]})";
          CHECK(p.serve_command(srv_m5, vs8.data(), vs8.size()) == CRUCIBLE_OK);
          const std::string shut_m5 = R"({"op":"shutdown"})";
          CHECK(p.serve_command(srv_m5, shut_m5.data(), shut_m5.size()) == CRUCIBLE_OK);
          int32_t sc_m5 = -1;
          CHECK(p.serve_stop(srv_m5, &sc_m5) == CRUCIBLE_OK && sc_m5 == 0);
        }
      }

      ::dlclose(handle);
    }
  }

  // 9. Deliverable 1 GPU parity: hybrid EXL3 pack with dense F16 indexer.wq_b.weight (tekosML layout).
  {
    const fs::path f16_dir = tmp / "ckpt_f16_wq_b";
    WriteSyntheticExl3Checkpoint(f16_dir, /*dense_f16_wq_b=*/true);
    const Glm5NextConfig cfg_f16 = LoadGlm5NextConfig(f16_dir.string());
    st::Checkpoint ck_f16(f16_dir.string());
    const Glm5NextDeviceWeights dw_f16 = LoadGlm5NextGpuWeightsFromCheckpoint(f16_dir.string(), cfg_f16);
    CHECK(dw_f16.format == PackFormat::kExl3Mul1);
    CHECK(dw_f16.layers[1].mla.idx_wq_b.IsDenseF16() && dw_f16.layers[1].mla.idx_wq_b.dense_w == nullptr);
    CHECK(dw_f16.mtp_layers[0].mla.idx_wq_b.IsDenseF16() && dw_f16.mtp_layers[0].mla.idx_wq_b.dense_w == nullptr);
    HostState hst_f16;
    hst_f16.kda_conv.assign(3 * 3 * 128, 0.0f);
    hst_f16.kda_s.assign(2 * 64 * 64, 0.0f);
    hst_f16.mla_fp8.assign(64 * 128, 0);
    hst_f16.mla_sc.assign(64, 0.0f);
    hst_f16.idx_k.assign(64 * 64, 0.0f);
    hst_f16.idx_g.assign(64 * 64, 0.0f);
    hst_f16.mtp_mla_fp8.assign(64 * 128, 0);
    hst_f16.mtp_mla_sc.assign(64, 0.0f);
    Glm5NextDeviceState gst_f16(cfg_f16, 64);
    const std::vector<int> p_f16 = {3, 7, 11, 17, 23, 29, 31, 37};
    const auto cpu_pf_f16 = HostTextForward(ck_f16, cfg_f16, p_f16, nullptr, hst_f16);
    const auto gpu_pf_f16 = Glm5NextForwardTokensGpu(dw_f16, p_f16, nullptr, nullptr, gst_f16, ws, true, true);
    float f16_err = 0.0f;
    int top_c = 0, top_g = 0;
    for (int i = 0; i < 128; ++i) {
      f16_err = std::max(f16_err, std::fabs(cpu_pf_f16[i] - gpu_pf_f16[i]));
      if (cpu_pf_f16[i] > cpu_pf_f16[top_c]) top_c = i;
      if (gpu_pf_f16[i] > gpu_pf_f16[top_g]) top_g = i;
    }
    CHECK(f16_err < 3.5e-2f && top_c == top_g);
    const auto cpu_dec_f16 = HostTextForward(ck_f16, cfg_f16, {top_c}, nullptr, hst_f16);
    const auto gpu_dec_f16 = Glm5NextForwardTokensGpu(dw_f16, {top_g}, nullptr, nullptr, gst_f16, ws, true, true);
    float f16_dec_err = 0.0f;
    for (int i = 0; i < 128; ++i) f16_dec_err = std::max(f16_dec_err, std::fabs(cpu_dec_f16[i] - gpu_dec_f16[i]));
    CHECK(f16_dec_err < 3.5e-2f);
  }

  // 10. Deliverable 2 GPU parity: GLM-5.3-Flash Rank-2 per-request abliteration (0-ULP b=0 & mixed batch).
  {
    auto unit_vec = [](int n, uint64_t seed) {
      std::vector<float> v(static_cast<size_t>(n));
      double s = 0.0;
      for (int i = 0; i < n; ++i) {
        v[static_cast<size_t>(i)] = DeterministicVal(seed, static_cast<size_t>(i), 1.0f);
        s += double(v[static_cast<size_t>(i)]) * double(v[static_cast<size_t>(i)]);
      }
      for (float& x : v) x = float(double(x) / std::sqrt(s));
      return v;
    };
    auto build_set = [&](bool zero_b) {
      crucible::AblationSet set;
      set.sha256 = std::string(64, 'b');
      auto add_site = [&](int layer, bool mlp, uint64_t seed) {
        crucible::AblationSite s;
        s.layer = layer;
        s.mlp = mlp;
        s.kind = mlp ? crucible::AblationKind::kMlp : crucible::AblationKind::kAttn;
        s.rank = 2;
        const auto a0 = unit_vec(128, seed);
        const auto a1 = unit_vec(128, seed + 1);
        s.a.insert(s.a.end(), a0.begin(), a0.end());
        s.a.insert(s.a.end(), a1.begin(), a1.end());
        if (zero_b) {
          s.b.assign(256u, 0.0f);
        } else {
          s.b.resize(256u);
          for (size_t i = 0; i < 256u; ++i) s.b[i] = DeterministicVal(seed + 10, i, 1.5f);
        }
        set.sites.push_back(std::move(s));
      };
      add_site(0, false, 9100);
      add_site(1, true, 9200);
      return set;
    };

    const auto dev_zero = crucible::FamilyDeviceAblation::Upload(build_set(true), 2, 128, true);
    const auto dev_nz = crucible::FamilyDeviceAblation::Upload(build_set(false), 2, 128, true);

    Glm5NextDeviceState st_stock(cfg, 64), st_zero(cfg, 64), st_abl(cfg, 64);
    const std::vector<int> p_ab = {5, 13, 19, 23};
    const auto logits_stock = Glm5NextForwardTokensGpu(dw, p_ab, nullptr, nullptr, st_stock, ws, true, true);
    const auto logits_zero = Glm5NextForwardTokensGpu(
        dw, p_ab, nullptr, nullptr, st_zero, ws, true, true, nullptr, nullptr,
        crucible::MakeSingleRowAblationPass(&dev_zero, true));
    const auto logits_abl = Glm5NextForwardTokensGpu(
        dw, p_ab, nullptr, nullptr, st_abl, ws, true, true, nullptr, nullptr,
        crucible::MakeSingleRowAblationPass(&dev_nz, true));
    CHECK(std::memcmp(logits_stock.data(), logits_zero.data(), logits_stock.size() * sizeof(float)) == 0);
    float diff_nz = 0.0f;
    for (size_t i = 0; i < logits_stock.size(); ++i) diff_nz = std::max(diff_nz, std::fabs(logits_stock[i] - logits_abl[i]));
    CHECK(diff_nz > 1e-3f);

    // Mixed batched decode: slot 0 ablated, slot 1 stock; stock slot 1 must stay 0-ULP identical to stock batch!
    Glm5NextDeviceState mb0_s(cfg, 64), mb1_s(cfg, 64), mb0_m(cfg, 64), mb1_m(cfg, 64), solo_a(cfg, 64);
    (void)Glm5NextForwardTokensGpu(dw, p_ab, nullptr, nullptr, mb0_s, ws, true, true);
    (void)Glm5NextForwardTokensGpu(dw, {7, 11, 17}, nullptr, nullptr, mb1_s, ws, true, true);
    (void)Glm5NextForwardTokensGpu(dw, p_ab, nullptr, nullptr, mb0_m, ws, true, true);
    (void)Glm5NextForwardTokensGpu(dw, {7, 11, 17}, nullptr, nullptr, mb1_m, ws, true, true);
    (void)Glm5NextForwardTokensGpu(dw, p_ab, nullptr, nullptr, solo_a, ws, true, true);
    const auto batch_stock = Glm5NextForwardBatchedDecodeGpu(dw, {&mb0_s, &mb1_s}, {41, 43}, ws, true);
    const std::vector<bool> flags = {true, false};
    const auto batch_mixed = Glm5NextForwardBatchedDecodeGpu(
        dw, {&mb0_m, &mb1_m}, {41, 43}, ws, true, nullptr,
        crucible::MakeBatchAblationPass(&dev_nz, flags));
    const auto single_abl = Glm5NextForwardTokensGpu(
        dw, {41}, nullptr, nullptr, solo_a, ws, true, true, nullptr, nullptr,
        crucible::MakeSingleRowAblationPass(&dev_nz, true));
    CHECK(std::memcmp(batch_stock.data() + 128, batch_mixed.data() + 128, 128 * sizeof(float)) == 0);
    float mix_err = 0.0f, mix_shift = 0.0f;
    for (int i = 0; i < 128; ++i) {
      mix_err = std::max(mix_err, std::fabs(single_abl[i] - batch_mixed[i]));
      mix_shift = std::max(mix_shift, std::fabs(batch_stock[i] - batch_mixed[i]));
    }
    CHECK(mix_err < 1e-4f && mix_shift > 1e-3f);

    // Review M10: also verify T=32 prefill path (use_fp16_streams = true) with b=0 matches stock.
    Glm5NextDeviceWorkspace ws32(cfg, /*max_rows=*/32, /*max_ctx=*/64, dw.max_kda_rank, /*max_logit_r=*/8);
    Glm5NextDeviceState st32_stock(cfg, 64), st32_zero(cfg, 64);
    std::vector<int> p32(32);
    for (int i = 0; i < 32; ++i) p32[static_cast<size_t>(i)] = (i * 7 + 3) % 120;
    const auto l32_stock = Glm5NextForwardTokensGpu(dw, p32, nullptr, nullptr, st32_stock, ws32, true, false);
    const auto l32_zero = Glm5NextForwardTokensGpu(
        dw, p32, nullptr, nullptr, st32_zero, ws32, true, false, nullptr, nullptr,
        crucible::MakeSingleRowAblationPass(&dev_zero, true));
    float t32_err = 0.0f;
    for (size_t i = 0; i < l32_stock.size(); ++i) t32_err = std::max(t32_err, std::fabs(l32_stock[i] - l32_zero[i]));
    CHECK(t32_err < 1e-5f);
  }

  // 11. v0.44.26 regressions: MTP-7 chain + early-stop pruning AND KDA-replay rollback up to k = 15 (0-ULP vs AR!).
  {
    Glm5NextDeviceWorkspace ws16(cfg, 32, 64, dw.max_kda_rank, 16);
    Glm5NextDeviceState s7_a(cfg, 64), s7_b(cfg, 64), s7_es(cfg, 64);
    (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, s7_a, ws16, true, true);
    (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, s7_b, ws16, true, true);
    (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, s7_es, ws16, true, true);
    const auto ch7 = Glm5NextProposeMtpDraftChainWithProbsGpu(dw, s7_a, 31, 7, ws16, true, nullptr);
    CHECK(ch7.tokens.size() == 7u && ch7.probs.size() == 7u);
    const auto ch7_b = Glm5NextProposeMtpDraftBatchChainWithProbsGpu(dw, {&s7_b}, {31}, 7, ws16, true, nullptr);
    CHECK(ch7_b.tokens.size() == 1u && ch7_b.tokens[0] == ch7.tokens);
    const float high_floors[7] = {0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.9999f};
    const auto ch7_es = Glm5NextProposeMtpDraftChainWithProbsGpu(dw, s7_es, 31, 7, ws16, true, nullptr, nullptr,
                                                                 high_floors);
    CHECK(ch7_es.tokens.size() == 1u && ch7_es.tokens[0] == ch7.tokens[0]);

    // End-to-end k=15 verify + Glm5NextRestoreVerifyStepGpu for step_idx in {0, 1, 7, 14}: 0-ULP bit-exact vs AR!
    const std::vector<int> prefix_15 = {3, 7, 11, 17, 23, 29};
    const std::vector<int> verify_16 = {31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101};
    Glm5NextKdaRollbackBuffer rb15(cfg);
    for (int step_idx : {0, 1, 7, 14}) {
      Glm5NextDeviceState st_ver(cfg, 64), st_ar(cfg, 64);
      (void)Glm5NextForwardTokensGpu(dw, prefix_15, nullptr, nullptr, st_ver, ws16, true, false);
      (void)Glm5NextForwardTokensGpu(dw, prefix_15, nullptr, nullptr, st_ar, ws16, true, false);
      rb15.CaptureMtpOnly(st_ver, nullptr);
      const auto ver_logits =
          Glm5NextForwardTokensGpu(dw, verify_16, nullptr, nullptr, st_ver, ws16, false, false, nullptr, &rb15);
      Glm5NextRestoreVerifyStepGpu(rb15, step_idx, st_ver,
                                   ws16.mtp_trunk_h + static_cast<size_t>(step_idx) * cfg.geom.hidden_size, nullptr);
      const int vocab_16 = cfg.geom.vocab_size;
      for (int s = 0; s <= step_idx; ++s) {
        const auto ar_row =
            Glm5NextForwardTokensGpu(dw, {verify_16[static_cast<size_t>(s)]}, nullptr, nullptr, st_ar, ws16, true,
                                     false);
        // C1 regression: T=16 EXL3 verify logits at EVERY row must be 0-ULP bit-exact with T=1 AR under
        // CRUCIBLE_EXACT=1, and stay within tight float tolerance when fast non-exact kernels differ by T.
        const float* ver_row = ver_logits.data() + static_cast<size_t>(s) * static_cast<size_t>(vocab_16);
        if (crucible::NumericsExact()) {
          CHECK(std::memcmp(ver_row, ar_row.data(), static_cast<size_t>(vocab_16) * sizeof(float)) == 0);
        } else {
          float row_diff = 0.0f;
          for (int vi = 0; vi < vocab_16; ++vi) {
            row_diff = std::max(row_diff, std::fabs(ver_row[vi] - ar_row[static_cast<size_t>(vi)]));
          }
          if (!(row_diff <= 5e-4f)) {
            std::fprintf(stderr, "T=16 verify vs AR diff at step_idx=%d s=%d: max_abs=%.6g\n", step_idx, s, row_diff);
          }
          CHECK(row_diff <= 5e-4f);
        }
      }
      CHECK(st_ver.pos == st_ar.pos);
      const auto next_ver = Glm5NextForwardTokensGpu(dw, {103}, nullptr, nullptr, st_ver, ws16, true, false);
      const auto next_ar = Glm5NextForwardTokensGpu(dw, {103}, nullptr, nullptr, st_ar, ws16, true, false);
      CHECK(std::memcmp(next_ver.data(), next_ar.data(), next_ver.size() * sizeof(float)) == 0);
    }
  }

  // 12. PR-B2 regressions: batched Glm5NextKdaShortConvStepBatchKernel 0-ULP parity and mixed warm_mask isolation.
  {
    // 12a. Direct Glm5NextKdaShortConvStepBatchKernel vs per-slot Step/Prefill kernels (tc={1, 3, 2}, 0-ULP!).
    constexpr int B_conv = 3;
    constexpr int kC = 384;
    constexpr int kK = 4;
    constexpr int kHist = kK - 1;
    const int tc_arr[B_conv] = {1, 3, 2};
    const int off_arr[B_conv] = {0, 1, 4};
    constexpr int T_tot = 6;
    std::vector<float> h_x(static_cast<size_t>(T_tot * kC));
    std::vector<float> h_w(static_cast<size_t>(kC * kK));
    std::vector<float> h_st0[B_conv];
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = DeterministicVal(701, i, 0.5f);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = DeterministicVal(702, i, 0.25f);
    for (int b = 0; b < B_conv; ++b) {
      h_st0[b].resize(static_cast<size_t>(kHist * kC));
      for (size_t i = 0; i < h_st0[b].size(); ++i) h_st0[b][i] = DeterministicVal(710 + b, i, 0.3f);
    }
    float *d_x = nullptr, *d_w = nullptr, *d_out_b = nullptr, *d_out_r = nullptr;
    float *d_st_b[B_conv] = {}, *d_st_r[B_conv] = {};
    float *d_snap_b[B_conv] = {}, *d_snap_r[B_conv] = {};
    float *d_raw_b[B_conv] = {}, *d_raw_r[B_conv] = {};
    HIP_OK(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_w, h_w.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_out_b, h_x.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_out_r, h_x.size() * sizeof(float)));
    HIP_OK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice));
    Glm5NextKdaBatchSlotArgs kargs{};
    for (int b = 0; b < B_conv; ++b) {
      const size_t st_bytes = h_st0[b].size() * sizeof(float);
      HIP_OK(hipMalloc(&d_st_b[b], st_bytes));
      HIP_OK(hipMalloc(&d_st_r[b], st_bytes));
      HIP_OK(hipMemcpy(d_st_b[b], h_st0[b].data(), st_bytes, hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(d_st_r[b], h_st0[b].data(), st_bytes, hipMemcpyHostToDevice));
      kargs.conv_state[b] = d_st_b[b];
      kargs.off[b] = off_arr[b];
      kargs.tc[b] = tc_arr[b];
      if (tc_arr[b] > 1) {
        HIP_OK(hipMalloc(&d_snap_b[b], st_bytes));
        HIP_OK(hipMalloc(&d_snap_r[b], st_bytes));
        HIP_OK(hipMemset(d_snap_b[b], 0, st_bytes));
        HIP_OK(hipMemset(d_snap_r[b], 0, st_bytes));
        const size_t raw_bytes = static_cast<size_t>(tc_arr[b]) * kC * sizeof(float);
        HIP_OK(hipMalloc(&d_raw_b[b], raw_bytes));
        HIP_OK(hipMalloc(&d_raw_r[b], raw_bytes));
        HIP_OK(hipMemset(d_raw_b[b], 0, raw_bytes));
        HIP_OK(hipMemset(d_raw_r[b], 0, raw_bytes));
        kargs.conv_snap0[b] = d_snap_b[b];
        kargs.raw_qkv_base[b] = d_raw_b[b];
        kargs.raw_qkv_stride_f[b] = kC;
      }
    }
    const unsigned gx = static_cast<unsigned>((kC + 255) / 256);
    hipLaunchKernelGGL(Glm5NextKdaShortConvStepBatchKernel, dim3(gx, B_conv), dim3(256), 0, nullptr, d_x, d_w, nullptr,
                       kargs, B_conv, kC, kK, 1, d_out_b);
    for (int b = 0; b < B_conv; ++b) {
      const size_t roff = static_cast<size_t>(off_arr[b]) * kC;
      if (tc_arr[b] == 1) {
        hipLaunchKernelGGL(Glm5NextKdaShortConvStepKernel, dim3(gx), dim3(256), 0, nullptr, d_x + roff, d_w, nullptr,
                           kC, kK, 1, d_st_r[b], d_out_r + roff);
      } else {
        hipLaunchKernelGGL(Glm5NextKdaShortConvPrefillKernel, dim3(gx), dim3(256), 0, nullptr, d_x + roff, d_w, nullptr,
                           tc_arr[b], kC, kK, 1, d_st_r[b], d_out_r + roff, d_snap_r[b], d_raw_r[b], kC);
      }
    }
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> out_b(h_x.size()), out_r(h_x.size());
    HIP_OK(hipMemcpy(out_b.data(), d_out_b, out_b.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(out_r.data(), d_out_r, out_r.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(std::memcmp(out_b.data(), out_r.data(), out_b.size() * sizeof(float)) == 0);
    for (int b = 0; b < B_conv; ++b) {
      std::vector<float> sb(h_st0[b].size()), sr(h_st0[b].size());
      HIP_OK(hipMemcpy(sb.data(), d_st_b[b], sb.size() * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(sr.data(), d_st_r[b], sr.size() * sizeof(float), hipMemcpyDeviceToHost));
      CHECK(std::memcmp(sb.data(), sr.data(), sb.size() * sizeof(float)) == 0);
      if (tc_arr[b] > 1) {
        HIP_OK(hipMemcpy(sb.data(), d_snap_b[b], sb.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(sr.data(), d_snap_r[b], sr.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(std::memcmp(sb.data(), sr.data(), sb.size() * sizeof(float)) == 0);
        std::vector<float> rb_v(static_cast<size_t>(tc_arr[b] * kC)), rr_v(static_cast<size_t>(tc_arr[b] * kC));
        HIP_OK(hipMemcpy(rb_v.data(), d_raw_b[b], rb_v.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(rr_v.data(), d_raw_r[b], rr_v.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(std::memcmp(rb_v.data(), rr_v.data(), rb_v.size() * sizeof(float)) == 0);
        HIP_OK(hipFree(d_snap_b[b]));
        HIP_OK(hipFree(d_snap_r[b]));
        HIP_OK(hipFree(d_raw_b[b]));
        HIP_OK(hipFree(d_raw_r[b]));
      }
      HIP_OK(hipFree(d_st_b[b]));
      HIP_OK(hipFree(d_st_r[b]));
    }
    HIP_OK(hipFree(d_x));
    HIP_OK(hipFree(d_w));
    HIP_OK(hipFree(d_out_b));
    HIP_OK(hipFree(d_out_r));

    // 12b. Mixed-batch warm_mask isolation in Glm5NextForwardBatchedDecodeGpu:
    //      slot 0 (warm=1) warms identically to solo warm_mtp=true; slot 1 (warm=0) leaves MTP KV untouched.
    Glm5NextDeviceState s_mtp_mix(cfg, 64), s_nomtp_mix(cfg, 64), s_mtp_solo(cfg, 64);
    (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, s_mtp_mix, ws, true, true);
    (void)Glm5NextForwardTokensGpu(dw, {5, 13, 19, 23}, nullptr, nullptr, s_mtp_solo, ws, true, true);
    (void)Glm5NextForwardTokensGpu(dw, {7, 11, 17, 29}, nullptr, nullptr, s_nomtp_mix, ws, true, false);
    CHECK(s_nomtp_mix.mtp_warmed_pos == 0);
    const size_t mtp_kv_bytes = static_cast<size_t>(64) * static_cast<size_t>(cfg.geom.kv_lora_rank);
    std::vector<uint8_t> mtp_before(mtp_kv_bytes), mtp_after(mtp_kv_bytes);
    HIP_OK(hipMemcpy(mtp_before.data(), s_nomtp_mix.mtp_mla[0].latent_kv_fp8, mtp_kv_bytes, hipMemcpyDeviceToHost));
    const std::vector<uint8_t> warm_mask{1u, 0u};
    const auto mix_logits = Glm5NextForwardBatchedDecodeGpu(
        dw, {&s_mtp_mix, &s_nomtp_mix}, {41, 43}, ws, std::span<const uint8_t>(warm_mask));
    const auto solo_logits = Glm5NextForwardTokensGpu(dw, {41}, nullptr, nullptr, s_mtp_solo, ws, true, true);
    CHECK(s_mtp_mix.mtp_warmed_pos == s_mtp_solo.mtp_warmed_pos);
    CHECK(s_nomtp_mix.mtp_warmed_pos == 0);
    HIP_OK(hipMemcpy(mtp_after.data(), s_nomtp_mix.mtp_mla[0].latent_kv_fp8, mtp_kv_bytes, hipMemcpyDeviceToHost));
    CHECK(mtp_before == mtp_after);
    float mix_log_err = 0.0f;
    for (size_t i = 0; i < solo_logits.size(); ++i) mix_log_err = std::max(mix_log_err, std::fabs(mix_logits[i] - solo_logits[i]));
    CHECK(mix_log_err < 1e-4f);
    const auto d_mix = Glm5NextProposeMtpDraftGpu(dw, s_mtp_mix, 47, ws);
    const auto d_solo = Glm5NextProposeMtpDraftGpu(dw, s_mtp_solo, 47, ws);
    CHECK(d_mix.draft_token == d_solo.draft_token);
    float d_err = 0.0f;
    for (size_t i = 0; i < d_solo.logits.size(); ++i) d_err = std::max(d_err, std::fabs(d_mix.logits[i] - d_solo.logits[i]));
    CHECK(d_err < 1e-4f);

    bool bad_mask_threw = false;
    try {
      const std::vector<uint8_t> bad_mask{1u, 0u, 1u};
      (void)Glm5NextForwardBatchedDecodeGpu(dw, {&s_mtp_mix, &s_nomtp_mix}, {41, 43}, ws,
                                            std::span<const uint8_t>(bad_mask));
    } catch (const std::invalid_argument&) {
      bad_mask_threw = true;
    }
    CHECK(bad_mask_threw);
  }

  CheckBatchedGraphAndSparseB9(tmp / "batched_graph_b9");

  fs::remove_all(tmp);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_glm5next_e2e_synthetic: %d failures (vis=%.5f pf=%.5f dec=%.5f mtp=%.5f rb=%.5f)\n",
                 g_failures, vis_err, pf_err, dec_err, mtp_err, rb_err);
    return 1;
  }
  std::printf("test_glm5next_e2e_synthetic: PASS (vis_err=%.6f pf_err=%.6f dec_err=%.6f mtp_err=%.6f rb_err=%.6f)\n",
              vis_err, pf_err, dec_err, mtp_err, rb_err);
  return 0;
}
