// Pure-host C++20 unit tests for GLM-5.3-Flash (glm5_next) 151,554-tensor schema and fail-closed EXL3 pack reader.
#include "../../engine/model/glm5next/pack_reader.h"
#include "../../engine/model/glm5next/stream_loader.h"

#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace crucible::glm5next;

void Expect(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class Fn>
void ExpectThrows(Fn&& fn, const char* label) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  std::cerr << "FAIL: expected exception for " << label << "\n";
  std::exit(1);
}

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> data;
};

size_t DtypeWidth(const std::string& dt) {
  if (dt == "F32" || dt == "I32") return 4;
  if (dt == "F16" || dt == "BF16" || dt == "I16") return 2;
  if (dt == "U8" || dt == "F8_E4M3") return 1;
  throw std::runtime_error("unsupported test dtype " + dt);
}

TensorSpec MakeZeroTensor(std::string name, std::string dtype, std::vector<int64_t> shape) {
  size_t elems = 1;
  for (int64_t d : shape) elems *= static_cast<size_t>(d);
  TensorSpec ts;
  ts.name = std::move(name);
  ts.dtype = std::move(dtype);
  ts.shape = std::move(shape);
  ts.data.assign(elems * DtypeWidth(ts.dtype), 0);
  return ts;
}

TensorSpec MakeMul1Marker(std::string name, uint32_t marker = kExl3Mul1Marker) {
  TensorSpec ts;
  ts.name = std::move(name);
  ts.dtype = "I32";
  ts.shape = {};
  ts.data.resize(4);
  std::memcpy(ts.data.data(), &marker, 4);
  return ts;
}

void WriteSafetensorsCheckpoint(const std::filesystem::path& dir, const std::vector<TensorSpec>& tensors) {
  std::filesystem::create_directories(dir);
  const std::string shard = "model-00001-of-00001.safetensors";

  std::ostringstream hdr;
  hdr << "{";
  uint64_t offset = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    if (i > 0) hdr << ",";
    const uint64_t end = offset + t.data.size();
    hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
    for (size_t j = 0; j < t.shape.size(); ++j) {
      if (j > 0) hdr << ",";
      hdr << t.shape[j];
    }
    hdr << "],\"data_offsets\":[" << offset << "," << end << "]}";
    offset = end;
  }
  hdr << "}";
  const std::string hdr_str = hdr.str();
  const uint64_t hlen = hdr_str.size();

  {
    std::ofstream sf(dir / shard, std::ios::binary);
    uint8_t le[8];
    for (int b = 0; b < 8; ++b) le[b] = static_cast<uint8_t>((hlen >> (8 * b)) & 0xFFu);
    sf.write(reinterpret_cast<const char*>(le), 8);
    sf.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
      if (!t.data.empty()) {
        sf.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
      }
    }
  }

  {
    std::ofstream idx(dir / "model.safetensors.index.json");
    idx << "{\"metadata\":{\"total_size\":" << offset << "},\"weight_map\":{";
    for (size_t i = 0; i < tensors.size(); ++i) {
      if (i > 0) idx << ",";
      idx << "\"" << tensors[i].name << "\":\"" << shard << "\"";
    }
    idx << "}}\n";
  }
}

Glm5NextConfig MakeExl3TinyConfig() {
  Glm5NextConfig cfg;
  cfg.geom = kGlm5NextTiny;
  // Align every EXL3 dimension to multiples of 16 for synthetic EXL3 testing.
  cfg.geom.hidden_size = 32;
  cfg.geom.intermediate_size = 64;
  cfg.geom.vocab_size = 64;
  cfg.geom.kda_num_heads = 2;
  cfg.geom.kda_head_dim = 16;
  cfg.geom.num_attention_heads = 2;
  cfg.geom.num_key_value_heads = 2;
  cfg.geom.q_lora_rank = 16;
  cfg.geom.kv_lora_rank = 16;
  cfg.geom.qk_head_dim = 16;
  cfg.geom.qk_nope_head_dim = 16;
  cfg.geom.qk_rope_head_dim = 0;
  cfg.geom.v_head_dim = 16;
  cfg.geom.index_n_heads = 2;
  cfg.geom.index_head_dim = 16;
  cfg.geom.n_routed_experts = 4;
  cfg.geom.num_experts_per_tok = 2;
  cfg.geom.n_shared_experts = 1;
  cfg.geom.moe_intermediate_size = 32;
  cfg.layer_types = cfg.geom.DefaultLayerTypes();
  cfg.mlp_layer_types = cfg.geom.DefaultMlpTypes();
  cfg.has_vision = true;
  cfg.vision = kGlm5NextVisionTiny;
  cfg.vision.hidden_size = 16;
  cfg.vision.intermediate_size = 32;
  cfg.vision.num_heads = 2;
  cfg.vision.out_hidden_size = 32;
  cfg.vision.projection_intermediate_size = 48;
  return cfg;
}

void AddLinear(std::vector<TensorSpec>& out, const std::string& prefix, int in_dim, int out_dim, bool exl3,
               int exl3_k, bool with_bias) {
  if (exl3) {
    out.push_back(MakeZeroTensor(prefix + ".trellis", "I16", {in_dim / 16, out_dim / 16, exl3_k * 16}));
    out.push_back(MakeZeroTensor(prefix + ".suh", "F16", {in_dim}));
    out.push_back(MakeZeroTensor(prefix + ".svh", "F16", {out_dim}));
    out.push_back(MakeMul1Marker(prefix + ".mul1"));
    if (with_bias) out.push_back(MakeZeroTensor(prefix + ".bias", "BF16", {out_dim}));
  } else {
    out.push_back(MakeZeroTensor(prefix + ".weight", "BF16", {out_dim, in_dim}));
    if (with_bias) out.push_back(MakeZeroTensor(prefix + ".bias", "BF16", {out_dim}));
  }
}

void AddKdaTensors(std::vector<TensorSpec>& out, const std::string& lp, const Glm5NextGeometry& g, bool exl3) {
  const std::string ap = lp + "self_attn.";
  const int kw = g.KdaProjWidth();
  AddLinear(out, ap + "qkv_proj", g.hidden_size, 3 * kw, exl3, 4, false);
  AddLinear(out, ap + "o_proj", kw, g.hidden_size, exl3, 4, false);
  out.push_back(MakeZeroTensor(ap + "o_norm.weight", "F32", {g.kda_head_dim}));
  out.push_back(MakeZeroTensor(ap + "f_a_proj.weight", "BF16", {g.kda_head_dim, g.hidden_size}));
  out.push_back(MakeZeroTensor(ap + "f_b_proj.weight", "BF16", {kw, g.kda_head_dim}));
  out.push_back(MakeZeroTensor(ap + "g_a_proj.weight", "BF16", {g.kda_head_dim, g.hidden_size}));
  out.push_back(MakeZeroTensor(ap + "g_b_proj.weight", "BF16", {kw, g.kda_head_dim}));
  out.push_back(MakeZeroTensor(ap + "A_log", "F32", {g.kda_num_heads}));
  out.push_back(MakeZeroTensor(ap + "b_proj.weight", "BF16", {g.kda_num_heads, g.hidden_size}));
  out.push_back(MakeZeroTensor(ap + "conv1d.weight", "BF16", {3 * kw, 1, g.kda_short_conv_kernel}));
  out.push_back(MakeZeroTensor(ap + "dt_bias", "F32", {kw}));
}

void AddMlaTensors(std::vector<TensorSpec>& out, const std::string& lp, const Glm5NextGeometry& g, bool exl3) {
  const std::string ap = lp + "self_attn.";
  AddLinear(out, ap + "q_a_proj", g.hidden_size, g.q_lora_rank, exl3, 4, false);
  out.push_back(MakeZeroTensor(ap + "q_a_layernorm.weight", "F32", {g.q_lora_rank}));
  AddLinear(out, ap + "q_b_proj", g.q_lora_rank, g.MlaQWidth(), exl3, 4, false);
  AddLinear(out, ap + "kv_a_proj_with_mqa", g.hidden_size, g.kv_lora_rank, exl3, 4, false);
  out.push_back(MakeZeroTensor(ap + "kv_a_layernorm.weight", "F32", {g.kv_lora_rank}));
  out.push_back(MakeZeroTensor(ap + "kv_b_proj.weight", "BF16",
                               {g.num_attention_heads * (g.qk_nope_head_dim + g.v_head_dim), g.kv_lora_rank}));
  AddLinear(out, ap + "o_proj", g.MlaVWidth(), g.hidden_size, exl3, 4, false);
  AddLinear(out, ap + "indexer.wq_b", g.q_lora_rank, g.IndexerQWidth(), exl3, 4, false);
  out.push_back(MakeZeroTensor(ap + "indexer.wk.weight", "BF16", {g.index_head_dim, g.hidden_size}));
  out.push_back(MakeZeroTensor(ap + "indexer.k_norm.weight", "F32", {g.index_head_dim}));
  out.push_back(MakeZeroTensor(ap + "indexer.k_norm.bias", "F32", {g.index_head_dim}));
  out.push_back(MakeZeroTensor(ap + "indexer.weights_proj.weight", "F32", {g.index_n_heads, g.hidden_size}));
  out.push_back(MakeZeroTensor(ap + "indexer.index_kpool_compress_ape", "F32", {g.index_kpool, g.index_head_dim}));
  out.push_back(MakeZeroTensor(ap + "indexer.index_kpool_compress_gate", "F16", {g.index_head_dim, g.hidden_size}));
}

void AddMoeTensors(std::vector<TensorSpec>& out, const std::string& lp, const Glm5NextGeometry& g, bool exl3) {
  const std::string mp = lp + "mlp.";
  out.push_back(MakeZeroTensor(mp + "gate.weight", "F32", {g.n_routed_experts, g.hidden_size}));
  out.push_back(MakeZeroTensor(mp + "gate.e_score_correction_bias", "F32", {g.n_routed_experts}));
  const int sw = g.n_shared_experts * g.moe_intermediate_size;
  AddLinear(out, mp + "shared_experts.gate_proj", g.hidden_size, sw, exl3, 4, false);
  AddLinear(out, mp + "shared_experts.up_proj", g.hidden_size, sw, exl3, 4, false);
  AddLinear(out, mp + "shared_experts.down_proj", sw, g.hidden_size, exl3, 4, false);
  for (int e = 0; e < g.n_routed_experts; ++e) {
    const std::string ep = mp + "experts." + std::to_string(e) + ".";
    AddLinear(out, ep + "gate_proj", g.hidden_size, g.moe_intermediate_size, exl3, 3, false);
    AddLinear(out, ep + "up_proj", g.hidden_size, g.moe_intermediate_size, exl3, 3, false);
    AddLinear(out, ep + "down_proj", g.moe_intermediate_size, g.hidden_size, exl3, 3, false);
  }
}

std::vector<TensorSpec> BuildSyntheticPack(const Glm5NextConfig& cfg, bool exl3, bool include_qkv_fallback) {
  const auto& g = cfg.geom;
  std::vector<TensorSpec> out;
  out.push_back(MakeZeroTensor("model.language_model.embed_tokens.weight", "BF16", {g.vocab_size, g.hidden_size}));
  out.push_back(MakeZeroTensor("model.language_model.norm.weight", "F32", {g.hidden_size}));
  AddLinear(out, "lm_head", g.hidden_size, g.vocab_size, exl3, 6, false);

  for (int l = 0; l < g.num_hidden_layers; ++l) {
    const std::string lp = LayerPrefix(l);
    if (g.mhc) {
      const int64_t n = g.hc_mult;
      for (const char* tag : {"hc_attn_", "hc_ffn_"}) {
        out.push_back(MakeZeroTensor(lp + tag + "base", "F32", {n, n + 2}));
        out.push_back(MakeZeroTensor(lp + tag + "fn", "F32", {n * (n + 2), n * g.hidden_size}));
        out.push_back(MakeZeroTensor(lp + tag + "scale", "F32", {3}));
      }
    }
    out.push_back(MakeZeroTensor(lp + "input_layernorm.weight", "F32", {g.hidden_size}));
    out.push_back(MakeZeroTensor(lp + "post_attention_layernorm.weight", "F32", {g.hidden_size}));
    if (cfg.layer_types[static_cast<size_t>(l)] == LayerKind::kLinearKda) {
      AddKdaTensors(out, lp, g, exl3);
    } else {
      AddMlaTensors(out, lp, g, exl3);
    }
    if (cfg.mlp_layer_types[static_cast<size_t>(l)] == MlpKind::kDense) {
      AddLinear(out, lp + "mlp.gate_proj", g.hidden_size, g.intermediate_size, exl3, 4, false);
      AddLinear(out, lp + "mlp.up_proj", g.hidden_size, g.intermediate_size, exl3, 4, false);
      AddLinear(out, lp + "mlp.down_proj", g.intermediate_size, g.hidden_size, exl3, 4, false);
    } else {
      AddMoeTensors(out, lp, g, exl3);
    }
  }

  for (int m = 0; m < g.num_nextn_predict_layers; ++m) {
    const std::string lp = LayerPrefix(g.num_hidden_layers + m);
    out.push_back(MakeZeroTensor(lp + "enorm.weight", "F32", {g.hidden_size}));
    out.push_back(MakeZeroTensor(lp + "hnorm.weight", "F32", {g.hidden_size}));
    AddLinear(out, lp + "eh_proj", 2 * g.hidden_size, g.hidden_size, exl3, 4, false);
    out.push_back(MakeZeroTensor(lp + "shared_head.norm.weight", "F32", {g.hidden_size}));
    out.push_back(MakeZeroTensor(lp + "input_layernorm.weight", "F32", {g.hidden_size}));
    out.push_back(MakeZeroTensor(lp + "post_attention_layernorm.weight", "F32", {g.hidden_size}));
    AddMlaTensors(out, lp, g, exl3);
    AddMoeTensors(out, lp, g, exl3);
  }

  if (cfg.has_vision) {
    const auto& v = cfg.vision;
    out.push_back(MakeZeroTensor("model.visual.patch_embed.proj.weight", "BF16",
                                 {v.hidden_size, v.in_channels, v.temporal_patch_size, v.patch_size, v.patch_size}));
    out.push_back(MakeZeroTensor("model.visual.patch_embed.proj.bias", "BF16", {v.hidden_size}));
    for (int b = 0; b < v.depth; ++b) {
      const std::string bp = VisionBlockPrefix(b);
      out.push_back(MakeZeroTensor(bp + "norm1.weight", "F32", {v.hidden_size}));
      out.push_back(MakeZeroTensor(bp + "norm2.weight", "F32", {v.hidden_size}));
      out.push_back(MakeZeroTensor(bp + "attn.q_norm.weight", "F32", {v.HeadDim()}));
      out.push_back(MakeZeroTensor(bp + "attn.k_norm.weight", "F32", {v.HeadDim()}));
      if (exl3) {
        AddLinear(out, bp + "attn.q_proj", v.hidden_size, v.hidden_size, true, 4, v.attention_bias);
        AddLinear(out, bp + "attn.k_proj", v.hidden_size, v.hidden_size, true, 4, v.attention_bias);
        AddLinear(out, bp + "attn.v_proj", v.hidden_size, v.hidden_size, true, 4, v.attention_bias);
        if (include_qkv_fallback) {
          out.push_back(MakeZeroTensor(bp + "attn.qkv.weight", "BF16", {3 * v.hidden_size, v.hidden_size}));
          if (v.attention_bias) out.push_back(MakeZeroTensor(bp + "attn.qkv.bias", "BF16", {3 * v.hidden_size}));
        }
      } else {
        out.push_back(MakeZeroTensor(bp + "attn.qkv.weight", "BF16", {3 * v.hidden_size, v.hidden_size}));
        if (v.attention_bias) out.push_back(MakeZeroTensor(bp + "attn.qkv.bias", "BF16", {3 * v.hidden_size}));
      }
      AddLinear(out, bp + "attn.proj", v.hidden_size, v.hidden_size, exl3, 4, v.attention_bias);
      AddLinear(out, bp + "mlp.gate_proj", v.hidden_size, v.intermediate_size, exl3, 4, v.attention_bias);
      AddLinear(out, bp + "mlp.up_proj", v.hidden_size, v.intermediate_size, exl3, 4, v.attention_bias);
      AddLinear(out, bp + "mlp.down_proj", v.intermediate_size, v.hidden_size, exl3, 4, v.attention_bias);
    }
    out.push_back(MakeZeroTensor("model.visual.post_layernorm.weight", "F32", {v.hidden_size}));
    out.push_back(MakeZeroTensor("model.visual.downsample.weight", "BF16",
                                 {v.out_hidden_size, v.hidden_size, v.spatial_merge_size, v.spatial_merge_size}));
    out.push_back(MakeZeroTensor("model.visual.downsample.bias", "BF16", {v.out_hidden_size}));
    AddLinear(out, "model.visual.merger.proj", v.out_hidden_size, v.out_hidden_size, exl3, 4, false);
    out.push_back(MakeZeroTensor("model.visual.merger.post_projection_norm.weight", "F32", {v.out_hidden_size}));
    out.push_back(MakeZeroTensor("model.visual.merger.post_projection_norm.bias", "F32", {v.out_hidden_size}));
    AddLinear(out, "model.visual.merger.gate_proj", v.out_hidden_size, v.projection_intermediate_size, exl3, 4, false);
    AddLinear(out, "model.visual.merger.up_proj", v.out_hidden_size, v.projection_intermediate_size, exl3, 4, false);
    AddLinear(out, "model.visual.merger.down_proj", v.projection_intermediate_size, v.out_hidden_size, exl3, 4, false);
  }
  return out;
}

void TestExact151554Inventory() {
  Glm5NextConfig full;
  full.geom = kGlm5NextFlash;
  full.has_vision = true;
  full.vision = kGlm5NextVision;
  full.layer_types = full.geom.DefaultLayerTypes();
  full.mlp_layer_types = full.geom.DefaultMlpTypes();

  const auto names = ExpectedGlm5NextTensorNames(full, /*exl3_pack=*/true, /*include_vision_qkv_fallback=*/true);
  Expect(names.size() == 151554, "full EXL3 multimodal inventory must match exact 151,554 checkpoint tensors");
  std::unordered_set<std::string> uniq(names.begin(), names.end());
  Expect(uniq.size() == 151554, "every tensor name in the 151,554 inventory must be unique");

  // Spot-check key names across non-layer, KDA, MLA+DSA, dense MLP, MoE, MTP layer 45, and vision.
  Expect(uniq.count("lm_head.mul1") == 1, "lm_head.mul1 present");
  Expect(uniq.count("model.language_model.embed_tokens.weight") == 1, "embed_tokens present");
  Expect(uniq.count("model.language_model.layers.0.hc_attn_base") == 1, "layer 0 hc_attn_base present");
  Expect(uniq.count("model.language_model.layers.0.self_attn.qkv_proj.trellis") == 1, "layer 0 KDA qkv_proj");
  Expect(uniq.count("model.language_model.layers.0.mlp.gate_proj.trellis") == 1, "layer 0 dense MLP");
  Expect(uniq.count("model.language_model.layers.3.self_attn.indexer.wq_b.trellis") == 1, "layer 3 DSA indexer");
  Expect(uniq.count("model.language_model.layers.3.mlp.experts.287.down_proj.trellis") == 1, "layer 3 expert 287");
  Expect(uniq.count("model.language_model.layers.45.eh_proj.trellis") == 1, "layer 45 MTP eh_proj");
  Expect(uniq.count("model.language_model.layers.45.hc_attn_base") == 0, "layer 45 MTP has no hc_attn_base");
  Expect(uniq.count("model.visual.blocks.23.attn.q_proj.trellis") == 1, "vision block 23 EXL3 q_proj");
  Expect(uniq.count("model.visual.blocks.23.attn.qkv.weight") == 1, "vision block 23 fallback qkv.weight");
  Expect(uniq.count("model.visual.merger.post_projection_norm.bias") == 1, "vision merger norm bias");

  Expect(IsStrictFp32Tensor("model.language_model.layers.0.hc_attn_fn"), "hc_attn_fn strict FP32");
  Expect(IsStrictFp32Tensor("model.language_model.layers.0.self_attn.A_log"), "A_log strict FP32");
  Expect(IsStrictFp32Tensor("model.language_model.layers.3.mlp.gate.e_score_correction_bias"), "router bias FP32");
  Expect(IsStrictFp32Tensor("model.language_model.layers.3.self_attn.indexer.index_kpool_compress_gate"),
         "indexer compress gate FP32");
  Expect(!IsStrictFp32Tensor("model.language_model.layers.0.mlp.gate_proj.trellis"), "EXL3 trellis not strict FP32");
}

void TestSyntheticExl3AndDensePacks() {
  const Glm5NextConfig cfg = MakeExl3TinyConfig();
  const auto tmp_root = std::filesystem::temp_directory_path() / "crucible_glm5next_pack_test";
  std::filesystem::remove_all(tmp_root);

  // 1. Valid EXL3 pack with redundant vision attn.qkv.{weight,bias}.
  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/true);
    // Write known float values into norm.weight and test LoadTensorF32.
    for (auto& t : tensors) {
      if (t.name == "model.language_model.norm.weight") {
        std::vector<float> vals(static_cast<size_t>(cfg.geom.hidden_size));
        for (size_t i = 0; i < vals.size(); ++i) vals[i] = 1.0f + 0.01f * float(i);
        std::memcpy(t.data.data(), vals.data(), vals.size() * sizeof(float));
      }
      if (t.name == "model.language_model.layers.0.hc_attn_scale") {
        // Test F16 upcast tracking on a strict-FP32 tensor.
        t.dtype = "F16";
        t.data.assign(3 * 2, 0);
      }
    }
    const auto dir = tmp_root / "exl3_valid";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    const Glm5NextPackSummary sum = ValidateGlm5NextPack(ck, cfg);
    Expect(sum.format == PackFormat::kExl3Mul1, "detected EXL3 mul1 format");
    Expect(sum.num_layers_validated == cfg.geom.num_hidden_layers, "all trunk layers validated");
    Expect(sum.num_mtp_layers_validated == 1, "MTP layer validated");
    Expect(sum.num_vision_blocks_validated == cfg.vision.depth, "all vision blocks validated");
    Expect(sum.vision_exl3_split_blocks == cfg.vision.depth, "vision EXL3 split QKV detected");
    Expect(sum.vision_qkv_fallback_blocks == cfg.vision.depth, "vision redundant QKV validated");
    // Expect F16 strict-FP32 upcasts: 1 from layer 0 hc_attn_scale + 1 per MLA layer (layer 3 + MTP layer 4) gate.
    Expect(sum.fp16_to_fp32_upcasts == 3, "F16 strict-FP32 upcasts counted");
    Expect(sum.total_tensors_validated == tensors.size(), "exact tensor count validated");

    const auto loaded = LoadTensorF32(ck, "model.language_model.norm.weight",
                                      static_cast<size_t>(cfg.geom.hidden_size));
    Expect(std::fabs(loaded[5] - 1.05f) < 1e-6f, "LoadTensorF32 round-trip exact");
  }

  // 2. Valid dense BF16 pack.
  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/false, /*include_qkv_fallback=*/false);
    const auto dir = tmp_root / "dense_valid";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    const Glm5NextPackSummary sum = ValidateGlm5NextPack(ck, cfg);
    Expect(sum.format == PackFormat::kDenseBf16, "detected dense BF16 format");
    Expect(sum.linears.empty(), "dense pack has no EXL3 linears");
    Expect(sum.vision_qkv_fallback_blocks == cfg.vision.depth, "dense vision QKV validated");
    Expect(sum.total_tensors_validated == tensors.size(), "all dense tensors validated");
  }

  // 3. Fail closed on missing required tensor.
  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false);
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                 [](const TensorSpec& t) {
                                   return t.name == "model.language_model.layers.3.self_attn.indexer.wq_b.trellis";
                                 }),
                  tensors.end());
    const auto dir = tmp_root / "exl3_missing";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    ExpectThrows([&] { (void)ValidateGlm5NextPack(ck, cfg); }, "missing DSA indexer.wq_b.trellis");
  }

  // 4. Fail closed on bad mul1 codebook marker.
  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false);
    for (auto& t : tensors) {
      if (t.name == "lm_head.mul1") {
        const uint32_t bad = 0xDEADBEEFu;
        std::memcpy(t.data.data(), &bad, 4);
      }
    }
    const auto dir = tmp_root / "exl3_bad_mul1";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    ExpectThrows([&] { (void)ValidateGlm5NextPack(ck, cfg); }, "bad mul1 marker");
  }

  // 5. Fail closed on unsupported .out_scales tensor.
  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false);
    tensors.push_back(MakeZeroTensor("lm_head.out_scales", "F16", {cfg.geom.vocab_size}));
    const auto dir = tmp_root / "exl3_out_scales";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    ExpectThrows([&] { (void)ValidateGlm5NextPack(ck, cfg); }, "unsupported unfused out_scales");
  }

  // 6. Fail closed on KDA f_a_proj / f_b_proj inner-rank mismatch.
  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false);
    for (auto& t : tensors) {
      if (t.name == "model.language_model.layers.0.self_attn.f_b_proj.weight") {
        t = MakeZeroTensor(t.name, "BF16", {cfg.geom.KdaProjWidth(), cfg.geom.kda_head_dim - 2});
      }
    }
    const auto dir = tmp_root / "exl3_kda_rank_mismatch";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    ExpectThrows([&] { (void)ValidateGlm5NextPack(ck, cfg); }, "KDA f_a/f_b inner rank mismatch");
  }

  // 7. Regression (CRITICAL-1): half-integer EXL3 widths K2.5 (40 words) and K3.5 (56 words)
  //    must pass on routed experts and fail closed on non-expert matrices and unsupported half widths.
  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false);
    for (auto& t : tensors) {
      if (t.name == "model.language_model.layers.3.mlp.experts.0.gate_proj.trellis") {
        t = MakeZeroTensor(t.name, "I16", {cfg.geom.hidden_size / 16, cfg.geom.moe_intermediate_size / 16, 40});
      } else if (t.name == "model.language_model.layers.3.mlp.experts.1.up_proj.trellis") {
        t = MakeZeroTensor(t.name, "I16", {cfg.geom.hidden_size / 16, cfg.geom.moe_intermediate_size / 16, 56});
      }
    }
    const auto dir = tmp_root / "exl3_half_width_experts_ok";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    const Glm5NextPackSummary sum = ValidateGlm5NextPack(ck, cfg);
    bool saw_k25 = false;
    bool saw_k35 = false;
    for (const auto& lin : sum.linears) {
      if (lin.prefix == "model.language_model.layers.3.mlp.experts.0.gate_proj" && lin.k == 25) saw_k25 = true;
      if (lin.prefix == "model.language_model.layers.3.mlp.experts.1.up_proj" && lin.k == 35) saw_k35 = true;
    }
    Expect(saw_k25 && saw_k35, "routed experts accept K2.5 (40 words) and K3.5 (56 words)");
  }

  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false);
    for (auto& t : tensors) {
      if (t.name == "lm_head.trellis") {
        t = MakeZeroTensor(t.name, "I16", {cfg.geom.hidden_size / 16, cfg.geom.vocab_size / 16, 40});
      }
    }
    const auto dir = tmp_root / "exl3_half_width_non_expert_bad";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    ExpectThrows([&] { (void)ValidateGlm5NextPack(ck, cfg); }, "half-integer K2.5 rejected on non-expert lm_head");
  }

  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false);
    for (auto& t : tensors) {
      if (t.name == "model.language_model.layers.3.mlp.experts.0.gate_proj.trellis") {
        t = MakeZeroTensor(t.name, "I16", {cfg.geom.hidden_size / 16, cfg.geom.moe_intermediate_size / 16, 24});
      }
    }
    const auto dir = tmp_root / "exl3_half_width_unsupported_bad";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    ExpectThrows([&] { (void)ValidateGlm5NextPack(ck, cfg); }, "unsupported half-integer K1.5 (24 words) rejected");
  }

  // 8. Regression (CRITICAL-2): wrong index_kpool_compress_gate shape fails closed.
  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false);
    for (auto& t : tensors) {
      if (t.name == "model.language_model.layers.3.self_attn.indexer.index_kpool_compress_gate") {
        t = MakeZeroTensor(t.name, "F32", {cfg.geom.index_kpool, cfg.geom.index_head_dim});
      }
    }
    const auto dir = tmp_root / "exl3_bad_kpool_gate_shape";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    ExpectThrows([&] { (void)ValidateGlm5NextPack(ck, cfg); }, "wrong index_kpool_compress_gate shape rejected");
  }

  // 9. Unquantized F16 / BF16 indexer.wq_b.weight fallback in EXL3 packs (e.g. tekosML/GLM-5.3-Flash-EXL3-91GB).
  for (const char* dtype : {"F16", "BF16"}) {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false);
    const std::vector<std::string> targets = {
        "model.language_model.layers.3.self_attn.indexer.wq_b",
        "model.language_model.layers.4.self_attn.indexer.wq_b",
    };
    const size_t wq_elems = static_cast<size_t>(cfg.geom.IndexerQWidth()) * static_cast<size_t>(cfg.geom.q_lora_rank);
    std::vector<uint16_t> raw_bits(wq_elems);
    std::vector<float> expected_f32(wq_elems);
    for (size_t i = 0; i < wq_elems; ++i) {
      if (std::string(dtype) == "F16") {
        // Cover normal, negative, subnormal, and zero IEEE-754 F16 patterns.
        const uint16_t bits = (i == 0) ? 0x0000u
                              : (i == 1) ? 0x8000u
                              : (i == 2) ? 0x0001u
                              : (i == 3) ? 0x03FFu
                              : detail::HostF32ToF16Bits(0.015625f * float(int(i % 19) - 9));
        raw_bits[i] = bits;
        expected_f32[i] = crucible::EmbedF16ToF32(bits);
      } else {
        const uint16_t bits = detail::HostF32ToBf16Bits(0.03125f * float(int(i % 17) - 8));
        raw_bits[i] = bits;
        expected_f32[i] = detail::Bf16BitsToF32(bits);
      }
    }
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                 [&](const TensorSpec& t) {
                                   for (const auto& p : targets) {
                                     if (t.name == p + ".trellis" || t.name == p + ".suh" || t.name == p + ".svh" ||
                                         t.name == p + ".mul1") {
                                       return true;
                                     }
                                   }
                                   return false;
                                 }),
                  tensors.end());
    for (const auto& p : targets) {
      TensorSpec w;
      w.name = p + ".weight";
      w.dtype = dtype;
      w.shape = {cfg.geom.IndexerQWidth(), cfg.geom.q_lora_rank};
      w.data.resize(wq_elems * sizeof(uint16_t));
      std::memcpy(w.data.data(), raw_bits.data(), w.data.size());
      tensors.push_back(std::move(w));
    }
    const auto dir = tmp_root / (std::string("exl3_dense_wq_b_") + dtype);
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    const Glm5NextPackSummary sum = ValidateGlm5NextPack(ck, cfg);
    Expect(sum.format == PackFormat::kExl3Mul1, "hybrid EXL3 pack with dense indexer.wq_b stays kExl3Mul1");
    Expect(sum.total_tensors_validated == tensors.size(), "all hybrid EXL3 tensors validated");
    for (const auto& lin : sum.linears) {
      Expect(lin.prefix.find("indexer.wq_b") == std::string::npos, "dense indexer.wq_b not recorded as EXL3 linear");
    }
    for (const auto& p : targets) {
      const auto loaded = LoadTensorF32(ck, p + ".weight", wq_elems);
      Expect(std::memcmp(loaded.data(), expected_f32.data(), wq_elems * sizeof(float)) == 0,
             "LoadTensorF32 0-ULP parity for indexer.wq_b.weight");
      std::vector<float> streamed(wq_elems, -1.0f);
      std::vector<Glm5NextUploadOp> ops{
          MakeToF32Op(ck, p + ".weight", reinterpret_cast<uint8_t*>(streamed.data()), wq_elems)};
      struct HostSink {
        void Copy1D(uint8_t* dst, const uint8_t* src, size_t n, int) { std::memcpy(dst, src, n); }
        void Copy2D(uint8_t*, size_t, const uint8_t*, size_t, size_t, size_t, int) {
          throw std::logic_error("unexpected Copy2D");
        }
      } sink;
      Glm5NextStreamConfig sc;
      sc.num_workers = 1;
      (void)ExecuteGlm5NextStreamPlan(dir.string(), ops, sc, sink);
      Expect(std::memcmp(streamed.data(), expected_f32.data(), wq_elems * sizeof(float)) == 0,
             "stream loader 0-ULP parity for indexer.wq_b.weight");
    }
  }

  // 10. Fail closed on mixed EXL3 + dense indexer.wq_b, wrong shape, and bad dtype.
  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false);
    const std::string p = "model.language_model.layers.3.self_attn.indexer.wq_b";
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                 [&](const TensorSpec& t) { return t.name == p + ".trellis"; }),
                  tensors.end());
    tensors.push_back(MakeZeroTensor(p + ".weight", "F16", {cfg.geom.IndexerQWidth(), cfg.geom.q_lora_rank}));
    const auto dir = tmp_root / "exl3_mixed_wq_b_bad";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    ExpectThrows([&] { (void)ValidateGlm5NextPack(ck, cfg); }, "mixed dense+EXL3 indexer.wq_b rejected");
  }
  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false);
    const std::string p = "model.language_model.layers.3.self_attn.indexer.wq_b";
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                 [&](const TensorSpec& t) {
                                   return t.name == p + ".trellis" || t.name == p + ".suh" || t.name == p + ".svh" ||
                                          t.name == p + ".mul1";
                                 }),
                  tensors.end());
    tensors.push_back(MakeZeroTensor(p + ".weight", "F16", {cfg.geom.q_lora_rank, cfg.geom.IndexerQWidth()}));
    const auto dir = tmp_root / "exl3_bad_shape_wq_b";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    ExpectThrows([&] { (void)ValidateGlm5NextPack(ck, cfg); }, "transposed F16 indexer.wq_b.weight rejected");
  }
  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false);
    const std::string p = "model.language_model.layers.3.self_attn.indexer.wq_b";
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                 [&](const TensorSpec& t) {
                                   return t.name == p + ".trellis" || t.name == p + ".suh" || t.name == p + ".svh" ||
                                          t.name == p + ".mul1";
                                 }),
                  tensors.end());
    tensors.push_back(MakeZeroTensor(p + ".weight", "I16", {cfg.geom.IndexerQWidth(), cfg.geom.q_lora_rank}));
    const auto dir = tmp_root / "exl3_bad_dtype_wq_b";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    ExpectThrows([&] { (void)ValidateGlm5NextPack(ck, cfg); }, "non-float I16 indexer.wq_b.weight rejected");
  }
  {
    auto tensors = BuildSyntheticPack(cfg, /*exl3=*/false, /*include_qkv_fallback=*/false);
    const std::string p = "model.language_model.layers.3.self_attn.indexer.wq_b";
    tensors.push_back(MakeZeroTensor(p + ".trellis", "I16", {1, 1, 64}));
    const auto dir = tmp_root / "dense_stray_trellis_wq_b";
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    ExpectThrows([&] { (void)ValidateGlm5NextPack(ck, cfg); }, "dense pack with stray indexer.wq_b.trellis rejected");
  }

  std::filesystem::remove_all(tmp_root);
}

void TestExl3RepackAndHostMul1MatVec() {
  const int I = 128;
  const int O = 128;
  const uint16_t one_f16 = 0x3C00u;
  std::vector<uint16_t> suh(static_cast<size_t>(I), one_f16);
  std::vector<uint16_t> svh(static_cast<size_t>(O), one_f16);
  std::vector<float> x(static_cast<size_t>(I)), x2(static_cast<size_t>(I));
  for (int i = 0; i < I; ++i) {
    x[static_cast<size_t>(i)] = 0.01f * float((i % 13) - 6);
    x2[static_cast<size_t>(i)] = 2.0f * x[static_cast<size_t>(i)];
  }
  for (int k : {2, 4, 6, 25, 35}) {
    const size_t t_dwords = static_cast<size_t>(crucible::TileDwords(k));
    const size_t n_tiles = static_cast<size_t>((I / 16) * (O / 16));
    std::vector<uint32_t> raw(n_tiles * t_dwords);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint32_t>((i * 2654435761u) ^ 0xA5A55A5Au);
    std::vector<uint32_t> repacked(n_tiles * t_dwords, 0);
    RepackExl3TrellisToCrucible(reinterpret_cast<const uint8_t*>(raw.data()), I, O, k, repacked.data());
    std::vector<float> y1(static_cast<size_t>(O)), y2(static_cast<size_t>(O));
    HostExl3Mul1MatVec(repacked.data(), suh.data(), svh.data(), nullptr, x.data(), I, O, k, y1.data());
    HostExl3Mul1MatVec(repacked.data(), suh.data(), svh.data(), nullptr, x2.data(), I, O, k, y2.data());
    double max_err = 0.0;
    double norm = 0.0;
    for (int i = 0; i < O; ++i) {
      Expect(std::isfinite(y1[static_cast<size_t>(i)]), "EXL3 host output finite");
      max_err = std::max(max_err, std::fabs(double(y2[static_cast<size_t>(i)]) - 2.0 * double(y1[static_cast<size_t>(i)])));
      norm += double(y1[static_cast<size_t>(i)]) * double(y1[static_cast<size_t>(i)]);
    }
    Expect(norm > 1e-4, "EXL3 host matvec produces non-trivial output");
    Expect(max_err < 1e-4, "EXL3 host matvec is linear in x");
  }
  std::vector<uint32_t> dummy(64, 0);
  ExpectThrows([&] { RepackExl3TrellisToCrucible(reinterpret_cast<const uint8_t*>(dummy.data()), 64, 128, 4, dummy.data()); },
               "unaligned 64-dim repack rejected");
  ExpectThrows([&] { RepackExl3TrellisToCrucible(reinterpret_cast<const uint8_t*>(dummy.data()), 128, 128, 15, dummy.data()); },
               "unsupported K1.5 repack rejected");
}

// SEC-09: the loader picks dense or EXL3 for each linear prefix, so a tensor of the other format on that prefix is an
// error, also when a sibling linear has a different format.
void TestMixedLinearFormats() {
  const Glm5NextConfig cfg = MakeExl3TinyConfig();
  const auto root = std::filesystem::temp_directory_path() / ("crucible_glm5next_mixed_" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  const auto exl3_tower = [&] { return BuildSyntheticPack(cfg, /*exl3=*/true, /*include_qkv_fallback=*/false); };
  const auto dense_tower = [&] {  // an EXL3 text trunk with a dense vision tower
    std::vector<TensorSpec> out;
    for (const bool vision : {false, true}) {
      for (auto& t : BuildSyntheticPack(cfg, /*exl3=*/!vision, /*include_qkv_fallback=*/false)) {
        if (t.name.starts_with("model.visual.") == vision) out.push_back(std::move(t));
      }
    }
    return out;
  };
  int cases = 0;
  const auto validate = [&](const std::vector<TensorSpec>& tensors) {
    const auto dir = root / std::to_string(cases++);
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    (void)ValidateGlm5NextPack(ck, cfg);
  };
  const auto reject = [&](std::vector<TensorSpec> tensors, const std::string& stray) {
    tensors.push_back(MakeZeroTensor(stray, "U8", {1}));
    ExpectThrows([&] { validate(tensors); }, ("stray " + stray).c_str());
  };
  const std::string block = VisionBlockPrefix(0), merger = "model.visual.merger.";
  validate(dense_tower());
  for (const auto& name : {block + "mlp.up_proj.trellis", merger + "up_proj.trellis", block + "attn.k_proj.trellis",
                           block + "attn.qkv.trellis", block + "attn.qkv.mul1", block + "attn.proj.suh", block + "attn.q_proj.suh",
                           block + "mlp.down_proj.svh", merger + "gate_proj.mul1", merger + "proj.mcg",
                           merger + "down_proj.out_scales"}) {
    reject(dense_tower(), name);
  }
  for (const auto& name : {block + "mlp.gate_proj.weight", block + "attn.proj.weight", block + "attn.v_proj.weight",
                           block + "attn.qkv.trellis", merger + "proj.weight", std::string("lm_head.weight")}) {
    reject(exl3_tower(), name);
  }
  // One dense linear in an EXL3 block is a complete, consistent choice for its own prefix.
  auto one_dense = exl3_tower();
  const std::string up = block + "mlp.up_proj.";
  std::erase_if(one_dense, [&](const TensorSpec& t) { return t.name.starts_with(up) && t.name != up + "bias"; });
  one_dense.push_back(MakeZeroTensor(up + "weight", "BF16", {cfg.vision.intermediate_size, cfg.vision.hidden_size}));
  validate(one_dense);
  std::filesystem::remove_all(root);
}

// SEC-09: the uploader indexes tr.shape[2] and sizes the device buffers from these tensors, so it checks them itself.
void TestUploadTensorShapes() {
  const auto root = std::filesystem::temp_directory_path() / ("crucible_glm5next_upload_" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  int cases = 0;
  const auto upload_k = [&](const std::vector<TensorSpec>& tensors, int in_dim, int out_dim) {
    const auto dir = root / std::to_string(cases++);
    WriteSafetensorsCheckpoint(dir, tensors);
    st::Checkpoint ck(dir.string());
    if (ck.Has("p.trellis")) return detail::RequireUploadTrellis(ck, "p", in_dim, out_dim, /*allow_half_width=*/true);
    (void)detail::RequireUploadWeight(ck, "p", in_dim, out_dim);
    return 0;
  };
  const auto rejects = [&](const std::vector<TensorSpec>& tensors, const char* label, int in_dim = 128, int out_dim = 256) {
    ExpectThrows([&] { (void)upload_k(tensors, in_dim, out_dim); }, label);
  };
  const auto trellis = [](const char* dtype, std::vector<int64_t> shape) {
    return MakeZeroTensor("p.trellis", dtype, std::move(shape));
  };
  Expect(upload_k({trellis("I16", {8, 16, 64})}, 128, 256) == 4, "K4 trellis accepted");
  rejects({trellis("U8", {8, 16, 64})}, "trellis dtype");
  rejects({trellis("I16", {1})}, "rank-1 trellis");
  rejects({trellis("I16", {8, 1024})}, "rank-2 trellis");
  rejects({trellis("I16", {8, 16, 32, 2})}, "rank-4 trellis");
  rejects({trellis("I16", {16, 8, 64})}, "transposed trellis");
  rejects({trellis("I16", {8, 16, 63})}, "trellis K width");
  rejects({trellis("I16", {4, 16, 64})}, "EXL3 width that is not a multiple of 128", 64, 256);
  rejects({trellis("I16", {8, 16, 64})}, "negative EXL3 widths", -128, -256);
  const auto weight = [](const char* dtype, std::vector<int64_t> shape) {
    return MakeZeroTensor("p.weight", dtype, std::move(shape));
  };
  rejects({trellis("I16", {8, 16, 64}), weight("BF16", {256, 128})}, "trellis and weight on one prefix");
  Expect(upload_k({weight("BF16", {256, 128})}, 128, 256) == 0, "dense weight accepted");
  rejects({weight("I16", {256, 128})}, "dense weight dtype");
  rejects({weight("BF16", {128, 256})}, "transposed dense weight");
  rejects({weight("BF16", {256 * 128})}, "rank-1 dense weight");
  rejects({weight("BF16", {256, 128}), MakeZeroTensor("p.suh", "F16", {128})}, "dense weight with an EXL3 sidecar");
  std::filesystem::remove_all(root);
}

// CFG-IO-07: config.json is a regular file of at most 4 MiB. The open must not block on a FIFO.
void TestConfigReadIsBounded() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("crucible_glm5next_config_io_" + std::to_string(::getpid()));
  const fs::path config = dir / "config.json";
  const std::string json = R"({"model_type":"glm5_next"})";
  constexpr size_t kLimit = size_t(4) << 20;
  fs::remove_all(dir);
  fs::create_directories(dir);
  const auto load_error = [&]() -> std::string {
    try {
      (void)LoadGlm5NextConfig(dir.string());
    } catch (const std::exception& e) {
      return e.what();
    }
    return "";
  };
  const auto expect_rejected = [&](const char* reason) {
    Expect(!IsGlm5NextCheckpoint(dir.string()), reason);
    Expect(load_error().find(reason) != std::string::npos, reason);
    fs::remove_all(config);
  };
  expect_rejected("cannot open");
  std::ofstream(dir / "blob") << json;
  fs::create_symlink("blob", config);  // a Hugging Face snapshot links into ../../blobs
  Expect(IsGlm5NextCheckpoint(dir.string()) && load_error().empty(), "symlinked config.json loads");
  fs::remove(config);
  std::ofstream(config) << json << std::string(kLimit - json.size(), ' ');
  Expect(IsGlm5NextCheckpoint(dir.string()) && load_error().empty(), "config.json at the size limit loads");
  std::ofstream(config, std::ios::app) << ' ';
  expect_rejected("4 MiB");
  fs::create_directory(config);
  expect_rejected("not a regular file");
  Expect(::mkfifo(config.c_str(), 0600) == 0, "mkfifo");
  expect_rejected("not a regular file");
  fs::remove_all(dir);
}

// CRU-M10: ValidateVisionTower and ValidateGlm5NextPack must reject 3 * vision.hidden_size > INT_MAX and unbounded hidden_size.
void TestVisionQkvOverflowRejected() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("crucible_glm5next_vis_qkv_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  const Glm5NextConfig base_cfg = MakeExl3TinyConfig();
  WriteSafetensorsCheckpoint(dir, BuildSyntheticPack(base_cfg, /*exl3=*/false, /*include_qkv_fallback=*/false));
  st::Checkpoint ck(dir.string());

  for (int bad_h : {715827883, 715827884, 65540}) {
    Glm5NextVisionGeometry bad_v = kGlm5NextVisionTiny;
    bad_v.spatial_merge_size = 1;
    bad_v.num_heads = 1;
    bad_v.hidden_size = bad_h;
    Glm5NextPackSummary sum;
    std::string what;
    try {
      detail::ValidateVisionTower(ck, bad_v, /*exl3=*/false, sum);
    } catch (const std::runtime_error& e) {
      what = e.what();
    }
    Expect(what.find("vision qkv width exceeds limits") != std::string::npos,
           "ValidateVisionTower rejects oversized vision.hidden_size before tensor checks");

    Glm5NextConfig bad_cfg = base_cfg;
    bad_cfg.has_vision = true;
    bad_cfg.vision = bad_v;
    ExpectThrows([&] { (void)ValidateGlm5NextPack(ck, bad_cfg); },
                 "ValidateGlm5NextPack rejects oversized vision.hidden_size");
  }
  fs::remove_all(dir);
}

}  // namespace

int main() {
  TestVisionQkvOverflowRejected();
  TestMixedLinearFormats();
  TestUploadTensorShapes();
  TestConfigReadIsBounded();
  TestExact151554Inventory();
  TestSyntheticExl3AndDensePacks();
  TestExl3RepackAndHostMul1MatVec();
  std::cout << "test_glm5next_pack_reader: PASS (151,554 inventory exact + EXL3/dense fail-closed + mul1 repack/matvec)\n";
  return 0;
}
