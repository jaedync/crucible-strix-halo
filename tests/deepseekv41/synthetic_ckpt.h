// Synthetic multi-shard DeepSeek-V4.1-Flash checkpoint generator for pure-host and gfx1151 GPU parity tests.
// Uses canonical DeepSeek-V4.1 tensor names matching pack_reader.h, stream_loader.h, dspark.h, and engram_reader.h.
#pragma once

#include "../../engine/exl3/host_exl3.h"
#include "../../engine/model/deepseekv41/config.h"
#include "../../engine/model/deepseekv41/engram_reader.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace crucible::deepseekv41::test_util {

struct RawTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

struct SyntheticCkptOptions {
  bool use_exl3 = false;
  bool include_dspark = true;
  bool include_engram = true;
  bool split_engram = false;  // 1214: indexed per-layer tables, BF16 q/k and block-scaled FP8 wkv.
  bool include_ape = true;
  bool pin_router_bias = false;
  bool mix_dense_exl3_experts = false;  // when true & use_exl3: expert 0 dense, rest EXL3
  int n_shared_experts = 1;
  int expert_k = 15;   // 15 (1.5 bpw) or 2 (2.0 bpw) for routed experts
  bool flash_1214 = false;
  bool flash_depth = false;  // Production prefill split with small matrices.
  bool rexl3 = false;
  bool external_engram = false;  // Local embedding shards with an EXL3 wkv and four expert widths.
  bool split_fp8_wo_a = false;
  int shared_k = 2;    // 2 (2.0 bpw) for shared experts
  int attn_k = 4;      // 4 for attention projections
  int wo_slice_k = 5;  // 5 for wo_a.slice.{0,1}
  int head_k = 6;      // 6 for head
  bool include_vision = false;
  bool vision_use_exl3 = false;         // split EXL3 K=6 (turboderp 1.68bpw style) vs fused dense BF16 (1214 / tekosML)
  bool vision_emit_dup_wqkv_w1 = false; // emit unused BF16 wqkv/w1 alongside split EXL3 (turboderp 1.68bpw quirk)
  bool vision_model_prefix = false;     // emit model.vision.* / model.aligner.* / model.image_*
  bool vision_distinct_bias_vl = false; // give gate.bias_vl a strong opposite bias from gate.bias
  int vision_k = 6;
  bool keep_all_drafts = false;  // zero confidence weights: each draft has confidence 0.5, the default limit
  uint32_t seed = 20261214u;
};

// The serve command that installs the identity Engram map. A plugin has its own copy of EngramIdentityMapForTest, so a
// dlopen test sends the map as the server does.
inline std::string IdentityEngramMapCommand(const DeepseekV41Config& cfg) {
  std::string cmd = R"({"op":"set_engram_token_map","ids":[)";
  for (int i = 0; i < cfg.geom.vocab_size; ++i) {
    if (i) cmd += ',';
    cmd += std::to_string(i % std::max(1, cfg.geom.engram_compressed_vocab_size));
  }
  return cmd + "]}";
}

inline void WriteSafetensorsFile(const std::filesystem::path& path, const std::vector<RawTensor>& tensors) {
  std::string hdr = "{";
  uint64_t off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (i > 0) hdr += ",";
    const auto& t = tensors[i];
    hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (size_t s = 0; s < t.shape.size(); ++s) {
      if (s > 0) hdr += ",";
      hdr += std::to_string(t.shape[s]);
    }
    const uint64_t end = off + t.bytes.size();
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
    off = end;
  }
  hdr += "}";
  const uint64_t hlen = hdr.size();
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), static_cast<std::streamsize>(hlen));
  for (const auto& t : tensors) {
    if (!t.bytes.empty()) {
      out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
  }
}

inline std::vector<uint8_t> PackBf16(const std::vector<float>& vals) {
  std::vector<uint8_t> out(vals.size() * 2u);
  for (size_t i = 0; i < vals.size(); ++i) {
    const uint16_t b = crucible::exl3_host::F32ToBf16Bits(vals[i]);
    std::memcpy(out.data() + i * 2u, &b, 2u);
  }
  return out;
}

inline std::vector<uint8_t> PackF32(const std::vector<float>& vals) {
  std::vector<uint8_t> out(vals.size() * 4u);
  if (!vals.empty()) std::memcpy(out.data(), vals.data(), out.size());
  return out;
}

inline std::vector<uint8_t> PackF16(const std::vector<float>& vals) {
  std::vector<uint8_t> out(vals.size() * 2u);
  for (size_t i = 0; i < vals.size(); ++i) {
    const uint16_t h = crucible::exl3_host::F32ToHalfBits(vals[i]);
    std::memcpy(out.data() + i * 2u, &h, 2u);
  }
  return out;
}

inline std::vector<float> RandNormal(std::mt19937& rng, size_t n, float stddev) {
  std::normal_distribution<float> dist(0.0f, stddev);
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
  return out;
}

inline void AppendLinear(std::vector<RawTensor>& dst, std::mt19937& rng, const std::string& prefix, int out_dim,
                         int in_dim, bool use_exl3, int exl3_k, float stddev = 0.04f) {
  const bool can_exl3 = use_exl3 && (in_dim >= 128) && (out_dim >= 128) && ((in_dim % 128) == 0) &&
                        ((out_dim % 128) == 0);
  if (!can_exl3) {
    dst.push_back({prefix + ".weight", "BF16", {out_dim, in_dim},
                   PackBf16(RandNormal(rng, static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim), stddev))});
    return;
  }
  const int A = in_dim / 16;
  const int B = out_dim / 16;
  const int td = crucible::TileDwords(exl3_k);
  const size_t n_bytes = static_cast<size_t>(A) * static_cast<size_t>(B) * static_cast<size_t>(td) * 4u;
  std::vector<uint8_t> trel(n_bytes);
  for (size_t i = 0; i < n_bytes; ++i) trel[i] = static_cast<uint8_t>(rng() & 0xFFu);
  dst.push_back({prefix + ".trellis", "I16", {A, B, td * 2}, std::move(trel)});

  std::vector<float> suh(static_cast<size_t>(in_dim), 0.16f);
  std::vector<float> svh(static_cast<size_t>(out_dim), 0.16f);
  for (int i = 0; i < in_dim; ++i) suh[static_cast<size_t>(i)] = (rng() & 1u) ? 0.16f : -0.16f;
  for (int o = 0; o < out_dim; ++o) svh[static_cast<size_t>(o)] = (rng() & 1u) ? 0.16f : -0.16f;
  dst.push_back({prefix + ".suh", "F16", {in_dim}, PackF16(suh)});
  dst.push_back({prefix + ".svh", "F16", {out_dim}, PackF16(svh)});

  std::vector<uint8_t> mul1(4, 0);
  const uint32_t mul1_val = 0x83DCD12Du;
  std::memcpy(mul1.data(), &mul1_val, 4);
  dst.push_back({prefix + ".mul1", "I32", {1}, std::move(mul1)});
}

inline void AppendBlockFp8(std::vector<RawTensor>& dst, const std::string& prefix, int rows, int cols) {
  std::vector<uint8_t> weights(rows * cols), scales((rows / 32) * (cols / 32));
  for (size_t i = 0; i < weights.size(); ++i) weights[i] = i % 3 ? 0xb0 : 0x38;
  for (size_t i = 0; i < scales.size(); ++i) scales[i] = 120 + i % 7;
  dst.push_back({prefix + ".weight", "F8_E4M3", {rows, cols}, std::move(weights)});
  dst.push_back({prefix + ".scale", "F8_E8M0", {rows / 32, cols / 32}, std::move(scales)});
}

inline void AppendNorm(std::vector<RawTensor>& dst, std::mt19937& rng, const std::string& name, int dim) {
  std::uniform_real_distribution<float> dist(0.85f, 1.15f);
  std::vector<float> v(static_cast<size_t>(dim));
  for (int i = 0; i < dim; ++i) v[static_cast<size_t>(i)] = dist(rng);
  dst.push_back({name, "F32", {dim}, PackF32(v)});
}

inline void AppendHcParams(std::vector<RawTensor>& dst, std::mt19937& rng, const std::string& prefix, int hc, int dim) {
  const int mix_hc = (2 + hc) * hc;
  const int flat = hc * dim;
  dst.push_back({prefix + "_fn", "F32", {mix_hc, flat},
                 PackF32(RandNormal(rng, static_cast<size_t>(mix_hc * flat), 0.03f))});
  dst.push_back({prefix + "_scale", "F32", {3}, PackF32({0.05f, 0.05f, 0.05f})});
  std::vector<float> base(static_cast<size_t>(mix_hc), 0.0f);
  for (int j = 0; j < hc; ++j) {
    base[static_cast<size_t>(j)] = -0.2f;
    base[static_cast<size_t>(hc + j)] = 0.0f;
    for (int k = 0; k < hc; ++k) {
      base[static_cast<size_t>(2 * hc + j * hc + k)] = (j == k) ? 2.0f : -1.0f;
    }
  }
  dst.push_back({prefix + "_base", "F32", {mix_hc}, PackF32(base)});
}

inline void BuildSyntheticCheckpoint(const std::filesystem::path& dir, const SyntheticCkptOptions& opt) {
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  std::mt19937 rng(opt.seed);

  const int kLayers = opt.flash_depth ? kDeepseekV41Flash.num_hidden_layers : 6;
  DeepseekV41Config layout;
  if (!opt.flash_depth) {
    layout.kv_source_layer_ids = {2, 4};
    layout.index_source_layer_ids = {2, 4, 5};
    layout.compress_ratios = {0, 0, 2, 2, 1, 1};
  }
  const auto array = [](const std::vector<int>& ids) {
    std::string out = "[";
    for (int id : ids) out += (out.size() == 1 ? "" : ", ") + std::to_string(id);
    return out + "]";
  };
  constexpr int kVocab = 256;
  constexpr int kHidden = 128;
  constexpr int kHc = 4;
  constexpr int kHeads = 2;
  constexpr int kHeadDim = 128;
  constexpr int kRopeDim = 64;
  constexpr int kQLora = 128;
  constexpr int kOGroups = 2;
  constexpr int kOLora = 128;
  const int kWindow = opt.flash_depth ? Dsv41PrefillPlan::kWindow : 8;
  constexpr int kIdxHeads = 4;
  constexpr int kIdxHeadDim = 64;
  constexpr int kIdxTopk = 3;
  constexpr int kCandBlk = 2;
  constexpr int kCandTopk = 2;
  constexpr int kMoeInter = 128;
  constexpr int kRouted = 8;
  auto expert_width = [&](int slot, int uniform) {
    constexpr int widths[] = {1, 15, 2, 25, 3, 35, 4};
    if (opt.external_engram) return widths[slot % 4];
    return opt.rexl3 ? widths[slot % 7] : uniform;
  };
  constexpr int kTopk = 2;
  const int kShared = std::max(0, opt.n_shared_experts);
  constexpr int kEngramMaxN = 3;
  constexpr int kEngramHeads = 2;
  constexpr int kEngramHeadDim = 32;  // ConcatDim = (3-1)*2*32 = 128 (EXL3-aligned, multiple of 32!)
  constexpr int64_t kEngramRows = 1024;
  constexpr int kEngramVocab = 64;
  constexpr int kMtpLayers = 3;
  constexpr int kDsparkBlock = 5;
  constexpr int kDsparkRouted = 4;
  constexpr int kDsparkTopk = 2;
  constexpr int kMarkovRank = 32;

  // 1. Write config.json matching config.h schema.
  const DeepseekV41VisionGeometry vg = kDeepseekV41TinyVision;
  {
    std::ofstream cfg(dir / "config.json");
    cfg << "{\n"
        << "  \"architectures\": [\"DeepseekV41ForCausalLM\"],\n"
        << "  \"model_type\": \"deepseek_v41\",\n"
        << "  \"image_token_id\": 250,\n"
        << "  \"text_config\": {\n"
        << "    \"model_type\": \"deepseek_v41_text\",\n"
        << "    \"vocab_size\": " << kVocab << ",\n"
        << "    \"hidden_size\": " << kHidden << ",\n"
        << "    \"num_hidden_layers\": " << kLayers << ",\n"
        << "    \"num_attention_heads\": " << kHeads << ",\n"
        << "    \"head_dim\": " << kHeadDim << ",\n"
        << "    \"qk_rope_head_dim\": " << kRopeDim << ",\n"
        << "    \"q_lora_rank\": " << kQLora << ",\n"
        << "    \"o_groups\": " << kOGroups << ",\n"
        << "    \"o_lora_rank\": " << kOLora << ",\n"
        << "    \"sliding_window\": " << kWindow << ",\n"
        << "    \"hc_mult\": " << kHc << ",\n"
        << "    \"hc_sinkhorn_iters\": 10,\n"
        << "    \"hc_eps\": 1e-20,\n"
        << "    \"rms_norm_eps\": 1e-20,\n"
        << "    \"max_position_embeddings\": 2048,\n"
        << "    \"original_max_position_embeddings\": 256,\n"
        << "    \"rope_theta\": 10000.0,\n"
        << "    \"compress_rope_theta\": 100000.0,\n"
        << "    \"rope_scaling\": {\"type\": \"yarn\", \"factor\": 2.0, \"beta_fast\": 32.0, \"beta_slow\": 1.0},\n"
        << "    \"kv_source_layer_ids\": " << array(layout.kv_source_layer_ids) << ",\n"
        << "    \"index_source_layer_ids\": " << array(layout.index_source_layer_ids) << ",\n"
        << "    \"candidate_source_layer_id\": " << layout.kv_source_layer_ids.back() << ",\n"
        << "    \"candidate_block_size\": " << kCandBlk << ",\n"
        << "    \"candidate_topk_blocks\": " << kCandTopk << ",\n"
        << "    \"compress_ratios\": " << array(layout.compress_ratios) << ",\n"
        << "    \"index_n_heads\": " << kIdxHeads << ",\n"
        << "    \"index_head_dim\": " << kIdxHeadDim << ",\n"
        << "    \"index_topk\": " << kIdxTopk << ",\n"
        << "    \"moe_intermediate_size\": " << kMoeInter << ",\n"
        << "    \"n_routed_experts\": " << kRouted << ",\n"
        << "    \"num_experts_per_tok\": " << kTopk << ",\n"
        << "    \"n_shared_experts\": " << kShared << ",\n"
        << "    \"scoring_func\": \"sqrtsoftplus\",\n"
        << "    \"topk_method\": \"noaux_tc\",\n"
        << "    \"norm_topk_prob\": true,\n"
        << "    \"gate_temp\": 0.5,\n"
        << "    \"routed_scaling_factor\": 1.8,\n"
        << "    \"swiglu_limit\": 7.0,\n"
        << "    \"engram_layer_ids\": " << (opt.include_engram ? "[1, 4]" : "[]") << ",\n"
        << "    \"engram_num_embeddings\": " << (opt.include_engram ? "[1024, 1024]" : "[]") << ",\n"
        << "    \"engram_max_ngram_size\": " << kEngramMaxN << ",\n"
        << "    \"engram_vocab_size\": " << kEngramVocab << ",\n"
        << "    \"engram_compressed_vocab_size\": " << kVocab << ",\n"
        << "    \"engram_n_heads\": " << kEngramHeads << ",\n"
        << "    \"engram_head_dim\": " << kEngramHeadDim << ",\n"
        << "    \"engram_pad_token_id\": 2,\n"
        << "    \"num_nextn_predict_layers\": " << (opt.include_dspark ? kMtpLayers : 0) << ",\n"
        << "    \"dspark_block_size\": " << kDsparkBlock << ",\n"
        << "    \"dspark_target_layer_ids\": " << (opt.flash_depth ? array(layout.dspark_target_layer_ids) : "[3, 4, 5]") << ",\n"
        << "    \"dspark_n_routed_experts\": " << kDsparkRouted << ",\n"
        << "    \"dspark_num_experts_per_tok\": " << kDsparkTopk << ",\n"
        << "    \"dspark_markov_rank\": " << kMarkovRank << ",\n"
        << "    \"dspark_noise_token_id\": 0,\n"
        << "    \"bos_token_id\": 0,\n"
        << "    \"eos_token_id\": [1],\n"
        << "    \"pad_token_id\": 2\n"
        << "  }";
    if (opt.include_vision) {
      cfg << ",\n"
          << "  \"vision_config\": {\n"
          << "    \"model_type\": \"deepseek_v41_vision\",\n"
          << "    \"num_hidden_layers\": " << vg.num_hidden_layers << ",\n"
          << "    \"hidden_size\": " << vg.hidden_size << ",\n"
          << "    \"num_attention_heads\": " << vg.num_attention_heads << ",\n"
          << "    \"intermediate_size\": " << vg.intermediate_size << ",\n"
          << "    \"patch_size\": " << vg.patch_size << ",\n"
          << "    \"rope_theta\": " << vg.rope_theta << ",\n"
          << "    \"downsample_ratio\": " << vg.downsample_ratio << ",\n"
          << "    \"max_image_tokens\": " << vg.max_image_tokens << ",\n"
          << "    \"min_pixels\": " << vg.min_pixels << ",\n"
          << "    \"max_wh_ratio\": null\n"
          << "  }\n";
    } else {
      cfg << "\n";
    }
    cfg << "}\n";
  }

  std::map<std::string, std::string> weight_map;
  auto emit_shard = [&](const std::string& shard_name, const std::vector<RawTensor>& tensors) {
    WriteSafetensorsFile(dir / shard_name, tensors);
    for (const auto& t : tensors) weight_map[t.name] = shard_name;
  };

  // 2. Embedding rows can reside outside the model index.
  if (opt.include_engram) {
    std::vector<RawTensor> eng_tensors;
    const int scale_cols = kEngramHeadDim / 32;
    for (int lid : {1, 4}) {
      std::vector<uint8_t> w_fp8(static_cast<size_t>(kEngramRows) * static_cast<size_t>(kEngramHeadDim));
      std::normal_distribution<float> dist(0.0f, 0.5f);
      for (size_t i = 0; i < w_fp8.size(); ++i) w_fp8[i] = F32ToF8E4M3Fn(dist(rng));
      std::vector<uint8_t> sc_e8m0(static_cast<size_t>(kEngramRows) * static_cast<size_t>(scale_cols), 125u);  // 2^-2
      const std::string base = "layers." + std::to_string(lid) + ".engram.embed.";
      eng_tensors.push_back({base + "weight", "F8_E4M3", {kEngramRows, kEngramHeadDim}, std::move(w_fp8)});
      eng_tensors.push_back({base + "scale", "F8_E8M0", {kEngramRows, scale_cols}, std::move(sc_e8m0)});
      if (opt.split_engram) {
        const std::string ep = "layers." + std::to_string(lid) + ".engram.";
        constexpr int rows = (kHc + 1) * kHidden, cols = (kEngramMaxN - 1) * kEngramHeads * kEngramHeadDim;
        std::vector<uint8_t> w(rows * cols), scales((rows / 32) * (cols / 32));
        for (size_t i = 0; i < w.size(); ++i) w[i] = i % 3 ? 0xb0 : 0x38;  // -0.5 or 1
        for (size_t i = 0; i < scales.size(); ++i) scales[i] = 118 + (i + lid) % 5;
        eng_tensors.push_back({ep + "q_weight", "BF16", {kHc, kHidden}, PackBf16(std::vector<float>(kHc * kHidden, 0.125f))});
        eng_tensors.push_back({ep + "k_weight", "BF16", {kHc, kHidden}, PackBf16(std::vector<float>(kHc * kHidden, -0.25f))});
        eng_tensors.push_back({ep + "wkv.weight", "F8_E4M3", {rows, cols}, std::move(w)});
        eng_tensors.push_back({ep + "wkv.scale", "F8_E8M0", {rows / 32, cols / 32}, std::move(scales)});
        emit_shard(lid == 1 ? "engram-00001-of-00002.safetensors" : "engram-00002-of-00002.safetensors", eng_tensors);
        eng_tensors.clear();
      }
    }
    if (opt.external_engram) {
      const std::string a = "model-00047-of-00048.safetensors", b = "model-00048-of-00048.safetensors";
      WriteSafetensorsFile(dir / a, {eng_tensors.at(0), eng_tensors.at(1)});
      WriteSafetensorsFile(dir / b, {eng_tensors.at(2), eng_tensors.at(3)});
      std::ofstream out(dir / "external_engram.json");
      out << R"({"source":"synthetic","weight_map":{)";
      for (size_t i = 0; i < eng_tensors.size(); ++i) {
        if (i) out << ',';
        out << '"' << eng_tensors[i].name << "\":\"" << (i < 2 ? a : b) << '"';
      }
      out << "}}";
    } else if (!opt.split_engram) {
      WriteSafetensorsFile(dir / "ngram_embedding.safetensors", eng_tensors);
    }
  }

  // 3. Build multi-shard model tensors (canonical names: embed, norm, head, layers.{l}.*, mtp.{m}.*).

  // Shard 1: embed, norm, head
  {
    std::vector<RawTensor> s1;
    s1.push_back({"embed.weight", "BF16", {kVocab, kHidden},
                  PackBf16(RandNormal(rng, static_cast<size_t>(kVocab * kHidden), 0.1f))});
    AppendNorm(s1, rng, "norm.weight", kHidden);
    AppendLinear(s1, rng, "head", kVocab, kHidden, opt.use_exl3, opt.head_k, 0.05f);
    emit_shard("model-00001-of-00005.safetensors", s1);
  }

  // Keep the same three backbone shards for both depths.
  for (int shard_idx = 0; shard_idx < 3; ++shard_idx) {
    std::vector<RawTensor> sl;
    for (int layer_idx = shard_idx * kLayers / 3; layer_idx < (shard_idx + 1) * kLayers / 3; ++layer_idx) {
      const std::string lp = "layers." + std::to_string(layer_idx);
      AppendNorm(sl, rng, lp + ".attn_norm.weight", kHidden);
      AppendNorm(sl, rng, lp + ".ffn_norm.weight", kHidden);
      AppendHcParams(sl, rng, lp + ".hc_attn", kHc, kHidden);
      AppendHcParams(sl, rng, lp + ".hc_ffn", kHc, kHidden);

      const std::string ap = lp + ".attn";
      if (opt.rexl3) AppendBlockFp8(sl, ap + ".wq_a", kQLora, kHidden);
      else AppendLinear(sl, rng, ap + ".wq_a", kQLora, kHidden, opt.use_exl3, opt.attn_k);
      AppendNorm(sl, rng, ap + ".q_norm.weight", kQLora);
      AppendLinear(sl, rng, ap + ".wq_b", kHeads * kHeadDim, kQLora, opt.use_exl3, opt.attn_k);
      if (opt.rexl3) AppendBlockFp8(sl, ap + ".wkv", kHeadDim, kHidden);
      else AppendLinear(sl, rng, ap + ".wkv", kHeadDim, kHidden, opt.use_exl3, opt.attn_k);
      AppendNorm(sl, rng, ap + ".kv_norm.weight", kHeadDim);
      sl.push_back({ap + ".attn_sink", "F32", {kHeads}, PackF32(RandNormal(rng, kHeads, 0.25f))});
      if (opt.rexl3) {
        if (opt.split_fp8_wo_a) {
          for (int grp = 0; grp < kOGroups; ++grp)
            AppendBlockFp8(sl, ap + ".wo_a.slice." + std::to_string(grp), kOLora, kHeads / kOGroups * kHeadDim);
        } else {
          AppendBlockFp8(sl, ap + ".wo_a", kOGroups * kOLora, kHeads / kOGroups * kHeadDim);
        }
      } else if (opt.use_exl3) {
        for (int grp = 0; grp < kOGroups; ++grp) {
          AppendLinear(sl, rng, ap + ".wo_a.slice." + std::to_string(grp), kOLora, (kHeads / kOGroups) * kHeadDim, true,
                       opt.wo_slice_k);
        }
      } else {
        sl.push_back({ap + ".wo_a.weight", "BF16", {kOGroups * kOLora, (kHeads / kOGroups) * kHeadDim},
                      PackBf16(RandNormal(rng, static_cast<size_t>(kOGroups * kOLora * (kHeads / kOGroups) * kHeadDim),
                                          0.04f))});
      }
      AppendLinear(sl, rng, ap + ".wo_b", kHidden, kOGroups * kOLora, opt.use_exl3, opt.attn_k);

      if (layout.IsKvSource(layer_idx)) {
        const std::string cp = ap + ".compressor";
        AppendLinear(sl, rng, cp + ".wkv", kHeadDim, kHidden, opt.use_exl3, opt.attn_k);
        if (layout.CompressRatio(layer_idx) > 1) {
          AppendLinear(sl, rng, cp + ".wgate", kHeadDim, kHidden, opt.use_exl3, opt.attn_k);
        }
        AppendNorm(sl, rng, cp + ".norm.weight", kHeadDim);
        if (opt.include_ape) {
          sl.push_back({cp + ".ape", "F32", {2, kHeadDim}, PackF32(RandNormal(rng, 2u * kHeadDim, 0.01f))});
        }
      }
      if (layout.IsIndexSource(layer_idx)) {
        const std::string ip = ap + ".indexer";
        if (opt.rexl3) AppendBlockFp8(sl, ip + ".wq_b", kIdxHeads * kIdxHeadDim, kQLora);
        else AppendLinear(sl, rng, ip + ".wq_b", kIdxHeads * kIdxHeadDim, kQLora, opt.use_exl3, opt.attn_k);
        AppendLinear(sl, rng, ip + ".weights_proj", kIdxHeads, kHidden, false, 0, 0.05f);
        if (layout.IsKvSource(layer_idx)) {
          AppendLinear(sl, rng, ip + ".wk", kIdxHeadDim, kHeadDim, false, 0, 0.05f);
          AppendNorm(sl, rng, ip + ".k_norm.weight", kIdxHeadDim);
        }
      }

      // Engram (L1, L4)
      if (opt.include_engram && !opt.split_engram && (layer_idx == 1 || layer_idx == 4)) {
        const std::string ep = lp + ".engram";
        const int eng_cat = (kEngramMaxN - 1) * kEngramHeads * kEngramHeadDim;
        AppendLinear(sl, rng, ep + ".wkv", (kHc + 1) * kHidden, eng_cat, opt.use_exl3, opt.attn_k);
        sl.push_back({ep + ".q_weight", "F32", {kHc, kHidden},
                      PackF32(RandNormal(rng, static_cast<size_t>(kHc * kHidden), 0.1f))});
        sl.push_back({ep + ".k_weight", "F32", {kHc, kHidden},
                      PackF32(RandNormal(rng, static_cast<size_t>(kHc * kHidden), 0.1f))});
      }

      // MoE
      const std::string fp = lp + ".ffn";
      AppendLinear(sl, rng, fp + ".gate", kRouted, kHidden, false, 0, 0.05f);
      std::vector<float> gbias = RandNormal(rng, kRouted, 0.05f);
      if (opt.pin_router_bias) {
        for (int e = 0; e < kRouted; ++e) gbias[static_cast<size_t>(e)] = (e < kTopk) ? 4.0f : -4.0f;
      }
      sl.push_back({fp + ".gate.bias", "F32", {kRouted}, PackF32(gbias)});
      std::vector<float> gbias_vl = RandNormal(rng, kRouted, 0.05f);
      if (opt.vision_distinct_bias_vl) {
        for (int e = 0; e < kRouted; ++e) gbias_vl[static_cast<size_t>(e)] = (e >= kRouted - kTopk) ? 6.0f : -6.0f;
      }
      sl.push_back({fp + ".gate.bias_vl", "F32", {kRouted}, PackF32(gbias_vl)});
      constexpr int gate_up[] = {2, 15, 15, 1, 15, 1};
      constexpr int down[] = {2, 25, 2, 2, 25, 2};
      const int gu = opt.flash_1214 ? gate_up[layer_idx % 6] : opt.expert_k;
      const int dn = opt.flash_1214 ? down[layer_idx % 6] : opt.expert_k;
      for (int e = 0; e < kRouted; ++e) {
        const std::string ex = fp + ".experts." + std::to_string(e);
        const bool ex_exl3 = opt.use_exl3 && !(opt.mix_dense_exl3_experts && e == 0);
        AppendLinear(sl, rng, ex + ".w1", kMoeInter, kHidden, ex_exl3, expert_width(e, gu));
        AppendLinear(sl, rng, ex + ".w3", kMoeInter, kHidden, ex_exl3, expert_width(e, gu));
        AppendLinear(sl, rng, ex + ".w2", kHidden, kMoeInter, ex_exl3, expert_width(e + 2, dn));
      }
      if (kShared > 0) {
        AppendLinear(sl, rng, fp + ".shared_experts.w1", kShared * kMoeInter, kHidden, opt.use_exl3, opt.shared_k);
        AppendLinear(sl, rng, fp + ".shared_experts.w3", kShared * kMoeInter, kHidden, opt.use_exl3, opt.shared_k);
        AppendLinear(sl, rng, fp + ".shared_experts.w2", kHidden, kShared * kMoeInter, opt.use_exl3, opt.shared_k);
      }
    }
    const std::string sname = "model-0000" + std::to_string(shard_idx + 2) + "-of-00005.safetensors";
    emit_shard(sname, sl);
  }

  // Shard 5: DSpark 3-layer MTP drafter (mtp.0..2)
  if (opt.include_dspark) {
    std::vector<RawTensor> s5;
    if (opt.rexl3) AppendBlockFp8(s5, "mtp.0.main_proj", kHidden, 3 * kHidden);
    else AppendLinear(s5, rng, "mtp.0.main_proj", kHidden, 3 * kHidden, opt.use_exl3, opt.attn_k);
    AppendNorm(s5, rng, "mtp.0.main_norm.weight", kHidden);
    for (int m = 0; m < kMtpLayers; ++m) {
      const std::string mp = "mtp." + std::to_string(m);
      AppendNorm(s5, rng, mp + ".attn_norm.weight", kHidden);
      AppendNorm(s5, rng, mp + ".ffn_norm.weight", kHidden);
      AppendHcParams(s5, rng, mp + ".hc_attn", kHc, kHidden);
      AppendHcParams(s5, rng, mp + ".hc_ffn", kHc, kHidden);

      const std::string ap = mp + ".attn";
      if (opt.rexl3) AppendBlockFp8(s5, ap + ".wq_a", kQLora, kHidden);
      else AppendLinear(s5, rng, ap + ".wq_a", kQLora, kHidden, opt.use_exl3, opt.attn_k);
      AppendNorm(s5, rng, ap + ".q_norm.weight", kQLora);
      if (opt.rexl3) AppendBlockFp8(s5, ap + ".wq_b", kHeads * kHeadDim, kQLora);
      else AppendLinear(s5, rng, ap + ".wq_b", kHeads * kHeadDim, kQLora, opt.use_exl3, opt.attn_k);
      if (opt.rexl3) AppendBlockFp8(s5, ap + ".wkv", kHeadDim, kHidden);
      else AppendLinear(s5, rng, ap + ".wkv", kHeadDim, kHidden, opt.use_exl3, opt.attn_k);
      AppendNorm(s5, rng, ap + ".kv_norm.weight", kHeadDim);
      s5.push_back({ap + ".attn_sink", "F32", {kHeads}, PackF32(RandNormal(rng, kHeads, 0.2f))});
      if (opt.rexl3) {
        if (opt.split_fp8_wo_a) {
          for (int grp = 0; grp < kOGroups; ++grp)
            AppendBlockFp8(s5, ap + ".wo_a.slice." + std::to_string(grp), kOLora, kHeads / kOGroups * kHeadDim);
        } else {
          AppendBlockFp8(s5, ap + ".wo_a", kOGroups * kOLora, kHeads / kOGroups * kHeadDim);
        }
      } else if (opt.use_exl3) {
        for (int grp = 0; grp < kOGroups; ++grp) {
          AppendLinear(s5, rng, ap + ".wo_a.slice." + std::to_string(grp), kOLora, (kHeads / kOGroups) * kHeadDim, true,
                       opt.wo_slice_k);
        }
      } else {
        s5.push_back({ap + ".wo_a.weight", "BF16", {kOGroups * kOLora, (kHeads / kOGroups) * kHeadDim},
                      PackBf16(RandNormal(rng, static_cast<size_t>(kOGroups * kOLora * (kHeads / kOGroups) * kHeadDim),
                                          0.04f))});
      }
      if (opt.rexl3) AppendBlockFp8(s5, ap + ".wo_b", kHidden, kOGroups * kOLora);
      else AppendLinear(s5, rng, ap + ".wo_b", kHidden, kOGroups * kOLora, opt.use_exl3, opt.attn_k);

      const std::string fp = mp + ".ffn";
      AppendLinear(s5, rng, fp + ".gate", kDsparkRouted, kHidden, false, 0, 0.05f);
      s5.push_back({fp + ".gate.bias", "F32", {kDsparkRouted}, PackF32(RandNormal(rng, kDsparkRouted, 0.05f))});
      const int draft_k = opt.flash_1214 ? 3 : opt.expert_k;
      for (int e = 0; e < kDsparkRouted; ++e) {
        const std::string ex = fp + ".experts." + std::to_string(e);
        AppendLinear(s5, rng, ex + ".w1", kMoeInter, kHidden, opt.use_exl3, expert_width(e, draft_k));
        AppendLinear(s5, rng, ex + ".w3", kMoeInter, kHidden, opt.use_exl3, expert_width(e, draft_k));
        AppendLinear(s5, rng, ex + ".w2", kHidden, kMoeInter, opt.use_exl3, expert_width(e + 2, draft_k));
      }
      if (kShared > 0) {
        if (opt.rexl3) AppendBlockFp8(s5, fp + ".shared_experts.w1", kShared * kMoeInter, kHidden);
        else AppendLinear(s5, rng, fp + ".shared_experts.w1", kShared * kMoeInter, kHidden, opt.use_exl3, opt.shared_k);
        if (opt.rexl3) AppendBlockFp8(s5, fp + ".shared_experts.w3", kShared * kMoeInter, kHidden);
        else AppendLinear(s5, rng, fp + ".shared_experts.w3", kShared * kMoeInter, kHidden, opt.use_exl3, opt.shared_k);
        if (opt.rexl3) AppendBlockFp8(s5, fp + ".shared_experts.w2", kHidden, kShared * kMoeInter);
        else AppendLinear(s5, rng, fp + ".shared_experts.w2", kHidden, kShared * kMoeInter, opt.use_exl3, opt.shared_k);
      }
    }
    const std::string last_mp = "mtp." + std::to_string(kMtpLayers - 1);
    AppendNorm(s5, rng, last_mp + ".norm.weight", kHidden);
    s5.push_back({last_mp + ".markov_head.markov_w1.weight", "BF16", {kVocab, kMarkovRank},
                  PackBf16(RandNormal(rng, static_cast<size_t>(kVocab * kMarkovRank), 0.1f))});
    AppendLinear(s5, rng, last_mp + ".markov_head.markov_w2", kVocab, kMarkovRank, false, 0, 0.08f);
    AppendLinear(s5, rng, last_mp + ".confidence_head.proj", 1, kHidden + kMarkovRank, false, 0,
                 opt.keep_all_drafts ? 0.0f : 0.05f);
    emit_shard("model-00005-of-00005.safetensors", s5);
  }

  // Shard 6 (optional): DeepSeek-V4.1 vision tower + 3x3 aligner + learned delimiters
  if (opt.include_vision) {
    std::vector<RawTensor> sv;
    const std::string vp = opt.vision_model_prefix ? "model.vision" : "vision";
    const std::string ap = opt.vision_model_prefix ? "model.aligner" : "aligner";
    const std::string dp = opt.vision_model_prefix ? "model." : "";
    const int VH = vg.hidden_size;
    const int VI = vg.intermediate_size;
    const int P = vg.PatchDim();
    const int A_in = vg.AlignerInDim();

    sv.push_back({vp + ".patch_embed.proj.weight", opt.vision_use_exl3 ? "F16" : "BF16", {VH, P},
                  opt.vision_use_exl3 ? PackF16(RandNormal(rng, static_cast<size_t>(VH * P), 0.06f))
                                      : PackBf16(RandNormal(rng, static_cast<size_t>(VH * P), 0.06f))});
    sv.push_back({vp + ".patch_embed.proj.bias", opt.vision_use_exl3 ? "F16" : "BF16", {VH},
                  opt.vision_use_exl3 ? PackF16(RandNormal(rng, static_cast<size_t>(VH), 0.02f))
                                      : PackBf16(RandNormal(rng, static_cast<size_t>(VH), 0.02f))});
    for (int l = 0; l < vg.num_hidden_layers; ++l) {
      const std::string bp = vp + ".blocks." + std::to_string(l);
      sv.push_back({bp + ".norm1.weight", "BF16", {VH},
                    PackBf16(std::vector<float>(static_cast<size_t>(VH), 1.0f + 0.03f * float(l)))});
      sv.push_back({bp + ".norm2.weight", "BF16", {VH},
                    PackBf16(std::vector<float>(static_cast<size_t>(VH), 0.95f + 0.04f * float(l)))});
      if (opt.vision_use_exl3) {
        AppendLinear(sv, rng, bp + ".attn.q_proj", VH, VH, true, opt.vision_k, 0.05f);
        sv.push_back({bp + ".attn.q_proj.bias", "F16", {VH}, PackF16(RandNormal(rng, static_cast<size_t>(VH), 0.02f))});
        AppendLinear(sv, rng, bp + ".attn.k_proj", VH, VH, true, opt.vision_k, 0.05f);
        sv.push_back({bp + ".attn.k_proj.bias", "F16", {VH}, PackF16(RandNormal(rng, static_cast<size_t>(VH), 0.02f))});
        AppendLinear(sv, rng, bp + ".attn.v_proj", VH, VH, true, opt.vision_k, 0.05f);
        sv.push_back({bp + ".attn.v_proj.bias", "F16", {VH}, PackF16(RandNormal(rng, static_cast<size_t>(VH), 0.02f))});
        if (opt.vision_emit_dup_wqkv_w1) {
          // Deliberately distinct garbage in unused BF16 duplicates to prove loader picks EXL3 split tensors.
          sv.push_back({bp + ".attn.wqkv.weight", "BF16", {3 * VH, VH},
                        PackBf16(std::vector<float>(static_cast<size_t>(3 * VH * VH), 9.0f))});
          sv.push_back({bp + ".attn.wqkv.bias", "BF16", {3 * VH},
                        PackBf16(std::vector<float>(static_cast<size_t>(3 * VH), 9.0f))});
        }
      } else {
        AppendLinear(sv, rng, bp + ".attn.wqkv", 3 * VH, VH, false, 0, 0.05f);
        sv.push_back({bp + ".attn.wqkv.bias", "BF16", {3 * VH}, PackBf16(RandNormal(rng, static_cast<size_t>(3 * VH), 0.02f))});
      }
      AppendLinear(sv, rng, bp + ".attn.wo", VH, VH, opt.vision_use_exl3, opt.vision_k, 0.05f);
      sv.push_back({bp + ".attn.wo.bias", opt.vision_use_exl3 ? "F16" : "BF16", {VH},
                    opt.vision_use_exl3 ? PackF16(RandNormal(rng, static_cast<size_t>(VH), 0.02f))
                                        : PackBf16(RandNormal(rng, static_cast<size_t>(VH), 0.02f))});
      if (opt.vision_use_exl3) {
        AppendLinear(sv, rng, bp + ".mlp.gate_proj", VI, VH, true, opt.vision_k, 0.05f);
        AppendLinear(sv, rng, bp + ".mlp.up_proj", VI, VH, true, opt.vision_k, 0.05f);
        if (opt.vision_emit_dup_wqkv_w1) {
          sv.push_back({bp + ".mlp.w1.weight", "BF16", {2 * VI, VH},
                        PackBf16(std::vector<float>(static_cast<size_t>(2 * VI * VH), -9.0f))});
        }
      } else {
        AppendLinear(sv, rng, bp + ".mlp.w1", 2 * VI, VH, false, 0, 0.05f);
      }
      AppendLinear(sv, rng, bp + ".mlp.w2", VH, VI, opt.vision_use_exl3, opt.vision_k, 0.05f);
    }
    sv.push_back({vp + ".norm.weight", "BF16", {VH}, PackBf16(std::vector<float>(static_cast<size_t>(VH), 1.05f))});
    AppendLinear(sv, rng, ap + ".w1", kHidden, A_in, opt.vision_use_exl3, opt.vision_k, 0.04f);
    sv.push_back({ap + ".w1.bias", opt.vision_use_exl3 ? "F16" : "BF16", {kHidden},
                  opt.vision_use_exl3 ? PackF16(RandNormal(rng, static_cast<size_t>(kHidden), 0.02f))
                                      : PackBf16(RandNormal(rng, static_cast<size_t>(kHidden), 0.02f))});
    AppendLinear(sv, rng, ap + ".w2", kHidden, kHidden, opt.vision_use_exl3, opt.vision_k, 0.04f);
    sv.push_back({ap + ".w2.bias", opt.vision_use_exl3 ? "F16" : "BF16", {kHidden},
                  opt.vision_use_exl3 ? PackF16(RandNormal(rng, static_cast<size_t>(kHidden), 0.02f))
                                      : PackBf16(RandNormal(rng, static_cast<size_t>(kHidden), 0.02f))});
    sv.push_back({dp + "image_start", "BF16", {kHidden}, PackBf16(RandNormal(rng, static_cast<size_t>(kHidden), 0.1f))});
    sv.push_back({dp + "image_newline", "BF16", {kHidden}, PackBf16(RandNormal(rng, static_cast<size_t>(kHidden), 0.1f))});
    sv.push_back({dp + "image_end", "BF16", {kHidden}, PackBf16(RandNormal(rng, static_cast<size_t>(kHidden), 0.1f))});
    emit_shard("model-00006-of-00006.safetensors", sv);
  }

  // 4. Write model.safetensors.index.json.
  {
    std::ofstream idx(dir / "model.safetensors.index.json");
    idx << "{\"weight_map\":{\n";
    bool first = true;
    for (const auto& [k, v] : weight_map) {
      if (!first) idx << ",\n";
      first = false;
      idx << "  \"" << k << "\": \"" << v << "\"";
    }
    idx << "\n}}\n";
  }
}

}  // namespace crucible::deepseekv41::test_util
