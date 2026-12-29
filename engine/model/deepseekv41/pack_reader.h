// Fail-closed safetensors index/shard loader for deepseek_v41 (dense BF16/F16/F32 and EXL3 mul1 K=1..8).
// Pure host C++20 with zero HIP dependency. Uses engine/exl3/host_exl3.h for all EXL3 transforms.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../exl3/host_exl3.h"
#include "../../exl3/safetensors.h"
#include "config.h"
#include "fp8_checkpoint.h"

namespace crucible::deepseekv41 {

struct HostLinear {
  int in_dim = 0;
  int out_dim = 0;
  int exl3_k = 0;  // 0 => dense weight_f32 [out_dim, in_dim]; >0 => EXL3 mul1 (1, 15, 2, 25, 3, 35, 4..8)
  std::vector<float> weight_f32;
  std::vector<uint32_t> exl3_tiles;
  std::vector<uint16_t> in_scale_f16;
  std::vector<uint16_t> out_scale_f16;

  bool IsValid() const noexcept {
    if (in_dim <= 0 || out_dim <= 0) return false;
    if (exl3_k == 0) return weight_f32.size() == static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
    return crucible::exl3_host::IsSupportedHostExl3K(exl3_k) &&
           in_scale_f16.size() == static_cast<size_t>(in_dim) &&
           out_scale_f16.size() == static_cast<size_t>(out_dim) && !exl3_tiles.empty();
  }

  void ApplyRow(const float* x, float* y, bool round_out_bf16 = false) const {
    if (exl3_k > 0) {
      crucible::exl3_host::HostMul1MatVec(exl3_tiles.data(), in_scale_f16.data(), out_scale_f16.data(), nullptr, x,
                                          in_dim, out_dim, exl3_k, y);
    } else {
      for (int o = 0; o < out_dim; ++o) {
        const float* row = weight_f32.data() + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
        double acc = 0.0;
        for (int i = 0; i < in_dim; ++i) acc += static_cast<double>(x[i]) * static_cast<double>(row[i]);
        y[o] = static_cast<float>(acc);
      }
    }
    if (round_out_bf16) {
      for (int o = 0; o < out_dim; ++o) {
        y[o] = crucible::exl3_host::Bf16BitsToF32(crucible::exl3_host::F32ToBf16Bits(y[o]));
      }
    }
  }
};

struct HostExpert {
  HostLinear w1;
  HostLinear w2;
  HostLinear w3;
};

struct HostCompressor {
  int ratio = 0;
  HostLinear wkv;
  HostLinear wgate;  // present when ratio > 1
  std::vector<float> norm_weight;
};

struct HostIndexer {
  bool owns_k = false;
  HostLinear wq_b;
  HostLinear weights_proj;
  HostLinear wk;              // present when owns_k
  std::vector<float> k_norm;  // present when owns_k
};

struct HostEngramLayer {
  int layer_id = -1;
  int slot_idx = -1;
  HostLinear wkv;
  std::vector<float> q_weight;  // [hc_mult * dim]
  std::vector<float> k_weight;  // [hc_mult * dim]
};

struct HostLayer {
  int layer_id = 0;
  int compress_ratio = 0;
  bool is_kv_source = false;
  bool is_index_source = false;
  bool has_engram = false;

  std::vector<float> attn_norm;
  std::vector<float> ffn_norm;
  std::vector<float> hc_attn_fn;     // [mix_hc * hc_mult * dim]
  std::vector<float> hc_attn_base;   // [mix_hc]
  std::vector<float> hc_attn_scale;  // [3]
  std::vector<float> hc_ffn_fn;      // [mix_hc * hc_mult * dim]
  std::vector<float> hc_ffn_base;    // [mix_hc]
  std::vector<float> hc_ffn_scale;   // [3]

  std::vector<float> attn_sink;  // [n_heads]
  HostLinear wq_a;
  std::vector<float> q_norm;
  HostLinear wq_b;
  HostLinear wkv;
  std::vector<float> kv_norm;
  // Block-diagonal grouped wo_a: one HostLinear per group (o_group_in_dim -> o_lora_rank).
  std::vector<HostLinear> wo_a_groups;
  HostLinear wo_b;

  HostCompressor compressor;
  HostIndexer indexer;
  HostEngramLayer engram;

  HostLinear gate_proj;
  std::vector<float> gate_bias;
  std::vector<float> gate_bias_vl;  // optional
  std::vector<HostExpert> experts;
  HostExpert shared_expert;
};

struct HostVisionBlock {
  std::vector<float> norm1;
  std::vector<float> norm2;
  bool split_qkv = false;
  HostLinear wqkv;
  std::vector<float> wqkv_bias;
  HostLinear q_proj;
  HostLinear k_proj;
  HostLinear v_proj;
  std::vector<float> q_bias;
  std::vector<float> k_bias;
  std::vector<float> v_bias;
  HostLinear wo;
  std::vector<float> wo_bias;
  bool split_mlp = false;
  HostLinear mlp_w1;
  HostLinear gate_proj;
  HostLinear up_proj;
  HostLinear mlp_w2;
};

struct DeepseekV41HostVisionWeights {
  bool loaded = false;
  DeepseekV41VisionGeometry vg;
  int text_hidden_size = 0;
  std::vector<float> patch_embed_w;  // [vg.hidden_size, 3 * P * P]
  std::vector<float> patch_embed_b;  // [vg.hidden_size]
  std::vector<HostVisionBlock> blocks;
  std::vector<float> final_norm;     // [vg.hidden_size]
  HostLinear aligner_w1;             // [text_hidden, vg.hidden_size * r * r]
  std::vector<float> aligner_b1;     // [text_hidden]
  HostLinear aligner_w2;             // [text_hidden, text_hidden]
  std::vector<float> aligner_b2;     // [text_hidden]
  std::vector<float> image_start;    // [text_hidden]
  std::vector<float> image_newline;  // [text_hidden]
  std::vector<float> image_end;      // [text_hidden]
};

struct DeepseekV41HostWeights {
  DeepseekV41Config cfg;
  std::vector<float> embed_f32;  // [vocab_size, hidden_size]
  std::vector<float> norm_weight;
  HostLinear head;
  std::vector<HostLayer> layers;
  EngramSsdTable engram_table;
  std::vector<int> engram_token_map;  // optional compressed token map loaded from checkpoint if present
  DeepseekV41HostVisionWeights vision;
};

namespace pack_detail {

inline bool HasTensor(const auto& ck, const std::string& name) { return ck.Has(name); }

inline std::vector<float> LoadTensorF32(auto& ck, const std::string& name,
                                        const std::vector<int64_t>& expected_shape) {
  if (!ck.Has(name)) {
    throw std::runtime_error("deepseek_v41 pack: missing tensor " + name);
  }
  const st::TensorInfo& ti = ck.Info(name);
  if (!expected_shape.empty() && ti.shape != expected_shape) {
    throw std::runtime_error("deepseek_v41 pack: shape mismatch on " + name);
  }
  size_t elems = 1;
  for (int64_t d : ti.shape) {
    if (d <= 0) throw std::runtime_error("deepseek_v41 pack: non-positive dim on " + name);
    elems *= static_cast<size_t>(d);
  }
  const uint8_t* raw = ck.Data(name);
  std::vector<float> out(elems);
  if (ti.dtype == "F32") {
    std::memcpy(out.data(), raw, elems * sizeof(float));
  } else if (ti.dtype == "BF16") {
    for (size_t i = 0; i < elems; ++i) {
      uint16_t b = 0;
      std::memcpy(&b, raw + i * 2, 2);
      out[i] = crucible::exl3_host::Bf16BitsToF32(b);
    }
  } else if (ti.dtype == "F16") {
    for (size_t i = 0; i < elems; ++i) {
      uint16_t b = 0;
      std::memcpy(&b, raw + i * 2, 2);
      out[i] = crucible::exl3_host::HalfBitsToF32(b);
    }
  } else {
    throw std::runtime_error("deepseek_v41 pack: unsupported dense dtype " + ti.dtype + " on " + name);
  }
  return out;
}

inline std::vector<float> LoadDenseLinear(auto& ck, const std::string& prefix, int in_dim, int out_dim) {
  if (!Dsv41BlockFp8(ck, prefix, in_dim, out_dim))
    return LoadTensorF32(ck, prefix + ".weight", {out_dim, in_dim});
  const size_t elems = static_cast<size_t>(in_dim) * out_dim;
  std::vector<uint8_t> scales(elems / 1024);
  ck.ReadBytes(prefix + ".scale", scales.data(), scales.size());
  const auto* weights = ck.Data(prefix + ".weight");
  std::vector<float> dense(elems);
  for (int o = 0; o < out_dim; ++o) {
    for (int i = 0; i < in_dim; i += 32) {
      const float s = F8E8M0ToF32(scales[static_cast<size_t>(o / 32) * (in_dim / 32) + i / 32]);
      const size_t start = static_cast<size_t>(o) * in_dim + i;
      for (int j = 0; j < 32; ++j) {
        const float w = F8E4M3FnToF32(weights[start + j]) * s;
        if (!std::isfinite(w)) throw std::runtime_error("deepseek_v41: non-finite FP8 weight on " + prefix);
        dense[start + j] = w;
      }
    }
  }
  return dense;
}

inline std::vector<uint16_t> LoadScaleF16(auto& ck, const std::string& name, int expected_len) {
  if (!ck.Has(name)) {
    throw std::runtime_error("deepseek_v41 pack: missing EXL3 scale tensor " + name);
  }
  const st::TensorInfo& ti = ck.Info(name);
  if (ti.shape.size() != 1 || ti.shape[0] != expected_len || ti.dtype != "F16") {
    throw std::runtime_error("deepseek_v41 pack: invalid EXL3 scale tensor " + name);
  }
  std::vector<uint16_t> out(static_cast<size_t>(expected_len));
  std::memcpy(out.data(), ck.Data(name), static_cast<size_t>(expected_len) * sizeof(uint16_t));
  return out;
}

inline std::string PickName(const auto& ck, const std::string& a, const std::string& b) {
  if (ck.Has(a)) return a;
  if (ck.Has(b)) return b;
  return a;
}

template <class Reader>
  requires (!std::is_same_v<std::remove_cvref_t<Reader>, st::Checkpoint>)
inline HostLinear LoadLinear(Reader& ck, const std::string& prefix, int in_dim, int out_dim) {
  HostLinear lin;
  lin.in_dim = in_dim;
  lin.out_dim = out_dim;
  const std::string trellis_name = prefix + ".trellis";
  if (ck.Has(trellis_name)) {
    const st::TensorInfo& ti = ck.Info(trellis_name);
    if (ti.dtype != "I16" || ti.shape.size() != 3 || ti.shape[0] != (in_dim / 16) || ti.shape[1] != (out_dim / 16)) {
      throw std::runtime_error("deepseek_v41 pack: invalid EXL3 trellis shape/dtype on " + trellis_name);
    }
    const int k = crucible::exl3_host::WidthCodeFromTrellisWords(ti.shape[2]);
    if (!crucible::exl3_host::IsSupportedHostExl3K(k)) {
      throw std::runtime_error("deepseek_v41 pack: unsupported EXL3 trellis width on " + trellis_name);
    }
    const std::string mul1_name = prefix + ".mul1";
    if (!ck.Has(mul1_name)) {
      throw std::runtime_error("deepseek_v41 pack: missing .mul1 codebook marker on " + prefix);
    }
    const st::TensorInfo& mi = ck.Info(mul1_name);
    if (mi.dtype != "I32" || (mi.end - mi.begin) != sizeof(uint32_t)) {
      throw std::runtime_error("deepseek_v41 pack: .mul1 marker must be a 4-byte I32 scalar on " + prefix);
    }
    uint32_t marker = 0;
    std::memcpy(&marker, ck.Data(mul1_name), sizeof(marker));
    const int cb = crucible::Exl3CodebookOfMarker(marker, false, prefix);
    if (cb != crucible::kCbMul1) {
      throw std::runtime_error("deepseek_v41 pack: only mul1 codebook is supported on " + prefix);
    }
    lin.exl3_k = k;
    lin.in_scale_f16 = LoadScaleF16(ck, prefix + ".suh", in_dim);
    lin.out_scale_f16 = LoadScaleF16(ck, prefix + ".svh", out_dim);
    const size_t n_tiles = static_cast<size_t>(in_dim / 16) * static_cast<size_t>(out_dim / 16);
    lin.exl3_tiles.resize(n_tiles * static_cast<size_t>(crucible::TileDwords(k)));
    crucible::exl3_host::RepackTrellisToCrucible(ck.Data(trellis_name), in_dim, out_dim, k, lin.exl3_tiles.data());
    return lin;
  }
  lin.weight_f32 = LoadDenseLinear(ck, prefix, in_dim, out_dim);
  return lin;
}

inline HostLinear LoadLinear(st::Checkpoint& index, const std::string& prefix, int in_dim, int out_dim) {
  Dsv41TensorReader ck(index);
  return LoadLinear(ck, prefix, in_dim, out_dim);
}

inline HostLinear LoadLinearAlt(auto& ck, const std::string& p1, const std::string& p2, int in_dim,
                                int out_dim) {
  if (ck.Has(p1 + ".trellis") || ck.Has(p1 + ".weight")) return LoadLinear(ck, p1, in_dim, out_dim);
  return LoadLinear(ck, p2, in_dim, out_dim);
}

inline HostExpert LoadExpert(auto& ck, const std::string& prefix, int dim, int inter_dim) {
  HostExpert ex;
  ex.w1 = LoadLinear(ck, prefix + ".w1", dim, inter_dim);
  ex.w2 = LoadLinear(ck, prefix + ".w2", inter_dim, dim);
  ex.w3 = LoadLinear(ck, prefix + ".w3", dim, inter_dim);
  return ex;
}

inline std::vector<float> LoadPatchEmbedWeightF32(Dsv41TensorReader& ck, const std::string& name, int hidden,
                                                  int patch_size) {
  if (!ck.Has(name)) {
    throw std::runtime_error("deepseek_v41 pack: missing vision patch embed tensor " + name);
  }
  const st::TensorInfo& ti = ck.Info(name);
  const int patch_dim = 3 * patch_size * patch_size;
  const bool shape_2d = (ti.shape.size() == 2 && ti.shape[0] == hidden && ti.shape[1] == patch_dim);
  const bool shape_4d = (ti.shape.size() == 4 && ti.shape[0] == hidden && ti.shape[1] == 3 &&
                         ti.shape[2] == patch_size && ti.shape[3] == patch_size);
  if (!shape_2d && !shape_4d) {
    throw std::runtime_error("deepseek_v41 pack: invalid patch embed shape on " + name);
  }
  return LoadTensorF32(ck, name, {});
}

// Loads DeepSeek-V4.1 vision tower + aligner + delimiter tensors into host memory (dense or EXL3 mul1).
// Supports both unprefixed (1017 / 1214) and model.-prefixed names, and both fused and split QKV/MLP layouts.
inline DeepseekV41HostVisionWeights LoadHostVisionWeights(Dsv41TensorReader& ck, const DeepseekV41Config& cfg) {
  if (!cfg.has_vision || !cfg.vision.IsValid()) {
    throw std::runtime_error("deepseek_v41 pack: --vision 1 requested, but config.json has no valid vision_config");
  }
  const DeepseekV41VisionGeometry& vg = cfg.vision;
  const int H = vg.hidden_size;
  const int I = vg.intermediate_size;
  const int D = cfg.geom.hidden_size;

  const std::string vp = ck.Has("vision.patch_embed.proj.weight")
                             ? "vision"
                             : (ck.Has("model.vision.patch_embed.proj.weight") ? "model.vision" : "");
  if (vp.empty()) {
    throw std::runtime_error(
        "deepseek_v41 pack: --vision 1 requested, but checkpoint is missing vision.patch_embed.proj.weight");
  }
  const std::string ap = (ck.Has("aligner.w1.trellis") || ck.Has("aligner.w1.weight")) ? "aligner" : "model.aligner";
  const std::string dp = ck.Has("image_start") ? "" : "model.";

  DeepseekV41HostVisionWeights out;
  out.vg = vg;
  out.text_hidden_size = D;
  out.patch_embed_w = LoadPatchEmbedWeightF32(ck, vp + ".patch_embed.proj.weight", H, vg.patch_size);
  out.patch_embed_b = LoadTensorF32(ck, vp + ".patch_embed.proj.bias", {H});
  out.final_norm = LoadTensorF32(ck, vp + ".norm.weight", {H});

  out.blocks.resize(static_cast<size_t>(vg.num_hidden_layers));
  for (int l = 0; l < vg.num_hidden_layers; ++l) {
    HostVisionBlock& blk = out.blocks[static_cast<size_t>(l)];
    const std::string bp = vp + ".blocks." + std::to_string(l);
    blk.norm1 = LoadTensorF32(ck, bp + ".norm1.weight", {H});
    blk.norm2 = LoadTensorF32(ck, bp + ".norm2.weight", {H});

    // QKV priority: fused EXL3 > split EXL3 > fused dense > split dense.
    const std::string qkv_p = bp + ".attn.wqkv";
    const std::string qp = bp + ".attn.q_proj";
    const std::string kp = bp + ".attn.k_proj";
    const std::string vp_p = bp + ".attn.v_proj";
    if (ck.Has(qkv_p + ".trellis")) {
      blk.split_qkv = false;
      blk.wqkv = LoadLinear(ck, qkv_p, H, 3 * H);
      blk.wqkv_bias = LoadTensorF32(ck, qkv_p + ".bias", {3 * H});
    } else if (ck.Has(qp + ".trellis")) {
      blk.split_qkv = true;
      blk.q_proj = LoadLinear(ck, qp, H, H);
      blk.k_proj = LoadLinear(ck, kp, H, H);
      blk.v_proj = LoadLinear(ck, vp_p, H, H);
      blk.q_bias = LoadTensorF32(ck, qp + ".bias", {H});
      blk.k_bias = LoadTensorF32(ck, kp + ".bias", {H});
      blk.v_bias = LoadTensorF32(ck, vp_p + ".bias", {H});
    } else if (ck.Has(qkv_p + ".weight")) {
      blk.split_qkv = false;
      blk.wqkv = LoadLinear(ck, qkv_p, H, 3 * H);
      blk.wqkv_bias = LoadTensorF32(ck, qkv_p + ".bias", {3 * H});
    } else {
      blk.split_qkv = true;
      blk.q_proj = LoadLinear(ck, qp, H, H);
      blk.k_proj = LoadLinear(ck, kp, H, H);
      blk.v_proj = LoadLinear(ck, vp_p, H, H);
      blk.q_bias = LoadTensorF32(ck, qp + ".bias", {H});
      blk.k_bias = LoadTensorF32(ck, kp + ".bias", {H});
      blk.v_bias = LoadTensorF32(ck, vp_p + ".bias", {H});
    }

    blk.wo = LoadLinear(ck, bp + ".attn.wo", H, H);
    blk.wo_bias = LoadTensorF32(ck, bp + ".attn.wo.bias", {H});

    // MLP in-projection priority: fused EXL3 > split EXL3 > fused dense > split dense.
    const std::string w1_p = bp + ".mlp.w1";
    const std::string gp = bp + ".mlp.gate_proj";
    const std::string up = bp + ".mlp.up_proj";
    if (ck.Has(w1_p + ".trellis")) {
      blk.split_mlp = false;
      blk.mlp_w1 = LoadLinear(ck, w1_p, H, 2 * I);
    } else if (ck.Has(gp + ".trellis")) {
      blk.split_mlp = true;
      blk.gate_proj = LoadLinear(ck, gp, H, I);
      blk.up_proj = LoadLinear(ck, up, H, I);
    } else if (ck.Has(w1_p + ".weight")) {
      blk.split_mlp = false;
      blk.mlp_w1 = LoadLinear(ck, w1_p, H, 2 * I);
    } else {
      blk.split_mlp = true;
      blk.gate_proj = LoadLinear(ck, gp, H, I);
      blk.up_proj = LoadLinear(ck, up, H, I);
    }
    blk.mlp_w2 = LoadLinear(ck, bp + ".mlp.w2", I, H);
  }

  out.aligner_w1 = LoadLinear(ck, ap + ".w1", vg.AlignerInDim(), D);
  out.aligner_b1 = LoadTensorF32(ck, ap + ".w1.bias", {D});
  out.aligner_w2 = LoadLinear(ck, ap + ".w2", D, D);
  out.aligner_b2 = LoadTensorF32(ck, ap + ".w2.bias", {D});
  out.image_start = LoadTensorF32(ck, dp + "image_start", {D});
  out.image_newline = LoadTensorF32(ck, dp + "image_newline", {D});
  out.image_end = LoadTensorF32(ck, dp + "image_end", {D});
  out.loaded = true;
  return out;
}

}  // namespace pack_detail

// Loads a complete synthetic or small DeepSeek-V4.1 checkpoint (dense and/or EXL3 mul1 K=1..8) plus optional SSD
// Engram projections into host memory. Keep the embedding rows on SSD.
// When include_vision is false, loads zero vision tensors (0-ULP invariant vs text-only mode).
inline DeepseekV41HostWeights LoadDeepseekV41HostCheckpoint(const std::string& dir, bool include_vision = false) {
  DeepseekV41HostWeights out;
  out.cfg = LoadDeepseekV41Config(dir);
  const DeepseekV41Geometry& g = out.cfg.geom;

  const std::filesystem::path root(dir);
  if (!std::filesystem::exists(root / "model.safetensors.index.json")) {
    throw std::runtime_error("deepseek_v41 pack: model.safetensors.index.json not found in " + dir);
  }
  st::Checkpoint index(dir);
  Dsv41TensorReader ck(index);
  out.engram_table.Open(index, out.cfg);

  out.embed_f32 = pack_detail::LoadTensorF32(
      ck, pack_detail::PickName(ck, "embed.weight", "model.embed_tokens.weight"), {g.vocab_size, g.hidden_size});
  out.norm_weight = pack_detail::LoadTensorF32(
      ck, pack_detail::PickName(ck, "norm.weight", "model.norm.weight"), {g.hidden_size});
  out.head = pack_detail::LoadLinearAlt(ck, "head", "lm_head", g.hidden_size, g.vocab_size);

  out.layers.resize(static_cast<size_t>(g.num_hidden_layers));
  for (int l = 0; l < g.num_hidden_layers; ++l) {
    HostLayer& hl = out.layers[static_cast<size_t>(l)];
    hl.layer_id = l;
    hl.compress_ratio = out.cfg.CompressRatio(l);
    hl.is_kv_source = out.cfg.IsKvSource(l);
    hl.is_index_source = out.cfg.IsIndexSource(l);
    const int engram_slot = out.cfg.EngramSlotIndex(l);
    hl.has_engram = (engram_slot >= 0);

    const std::string lp = ck.Has("layers." + std::to_string(l) + ".attn_norm.weight")
                               ? ("layers." + std::to_string(l))
                               : ("model.layers." + std::to_string(l));
    const std::string ap = ck.Has(lp + ".attn.attn_sink") ? (lp + ".attn") : (lp + ".self_attn");
    const std::string fp =
        (ck.Has(lp + ".ffn.gate.weight") || ck.Has(lp + ".ffn.gate.trellis")) ? (lp + ".ffn") : (lp + ".mlp");

    hl.attn_norm = pack_detail::LoadTensorF32(ck, lp + ".attn_norm.weight", {g.hidden_size});
    hl.ffn_norm = pack_detail::LoadTensorF32(ck, lp + ".ffn_norm.weight", {g.hidden_size});
    hl.hc_attn_fn = pack_detail::LoadTensorF32(ck, lp + ".hc_attn_fn", {g.MixHcDim(), g.HcFlatDim()});
    hl.hc_attn_base = pack_detail::LoadTensorF32(ck, lp + ".hc_attn_base", {g.MixHcDim()});
    hl.hc_attn_scale = pack_detail::LoadTensorF32(ck, lp + ".hc_attn_scale", {3});
    hl.hc_ffn_fn = pack_detail::LoadTensorF32(ck, lp + ".hc_ffn_fn", {g.MixHcDim(), g.HcFlatDim()});
    hl.hc_ffn_base = pack_detail::LoadTensorF32(ck, lp + ".hc_ffn_base", {g.MixHcDim()});
    hl.hc_ffn_scale = pack_detail::LoadTensorF32(ck, lp + ".hc_ffn_scale", {3});

    hl.attn_sink = pack_detail::LoadTensorF32(ck, ap + ".attn_sink", {g.num_attention_heads});
    hl.wq_a = pack_detail::LoadLinear(ck, ap + ".wq_a", g.hidden_size, g.q_lora_rank);
    hl.q_norm = pack_detail::LoadTensorF32(ck, ap + ".q_norm.weight", {g.q_lora_rank});
    hl.wq_b = pack_detail::LoadLinear(ck, ap + ".wq_b", g.q_lora_rank, g.num_attention_heads * g.head_dim);
    hl.wkv = pack_detail::LoadLinear(ck, ap + ".wkv", g.hidden_size, g.head_dim);
    hl.kv_norm = pack_detail::LoadTensorF32(ck, ap + ".kv_norm.weight", {g.head_dim});

    hl.wo_a_groups.resize(static_cast<size_t>(g.o_groups));
    const int grp_in = g.OGroupInDim();
    if (ck.Has(ap + ".wo_a.slice.0.trellis") || ck.Has(ap + ".wo_a.slice.0.weight")) {
      for (int grp = 0; grp < g.o_groups; ++grp) {
        hl.wo_a_groups[static_cast<size_t>(grp)] =
            pack_detail::LoadLinear(ck, ap + ".wo_a.slice." + std::to_string(grp), grp_in, g.o_lora_rank);
      }
    } else {
      const std::vector<float> full = pack_detail::LoadDenseLinear(ck, ap + ".wo_a", grp_in, g.OTotalRank());
      const size_t slice_elems = static_cast<size_t>(g.o_lora_rank) * static_cast<size_t>(grp_in);
      for (int grp = 0; grp < g.o_groups; ++grp) {
        HostLinear& sl = hl.wo_a_groups[static_cast<size_t>(grp)];
        sl.in_dim = grp_in;
        sl.out_dim = g.o_lora_rank;
        sl.exl3_k = 0;
        sl.weight_f32.assign(full.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(grp) * slice_elems),
                             full.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(grp + 1) * slice_elems));
      }
    }
    hl.wo_b = pack_detail::LoadLinear(ck, ap + ".wo_b", g.OTotalRank(), g.hidden_size);

    if (hl.is_kv_source) {
      hl.compressor.ratio = hl.compress_ratio;
      hl.compressor.wkv = pack_detail::LoadLinear(ck, ap + ".compressor.wkv", g.hidden_size, g.head_dim);
      if (hl.compress_ratio > 1) {
        hl.compressor.wgate = pack_detail::LoadLinear(ck, ap + ".compressor.wgate", g.hidden_size, g.head_dim);
      }
      hl.compressor.norm_weight = pack_detail::LoadTensorF32(ck, ap + ".compressor.norm.weight", {g.head_dim});
    }

    if (hl.is_index_source) {
      hl.indexer.owns_k = hl.is_kv_source;
      hl.indexer.wq_b = pack_detail::LoadLinear(ck, ap + ".indexer.wq_b", g.q_lora_rank, g.index_n_heads * g.index_head_dim);
      hl.indexer.weights_proj =
          pack_detail::LoadLinear(ck, ap + ".indexer.weights_proj", g.hidden_size, g.index_n_heads);
      if (hl.indexer.owns_k) {
        hl.indexer.wk = pack_detail::LoadLinear(ck, ap + ".indexer.wk", g.head_dim, g.index_head_dim);
        hl.indexer.k_norm = pack_detail::LoadTensorF32(ck, ap + ".indexer.k_norm.weight", {g.index_head_dim});
      }
    }

    if (hl.has_engram) {
      hl.engram.layer_id = l;
      hl.engram.slot_idx = engram_slot;
      const auto& p = out.engram_table.Layers()[engram_slot].fp8;
      if (p) {
        auto& lin = hl.engram.wkv;
        lin.in_dim = static_cast<int>(p.cols);
        lin.out_dim = static_cast<int>(p.rows);
        lin.weight_f32.resize(p.rows * p.cols);
        hl.engram.q_weight.resize(p.norm_elems);
        hl.engram.k_weight.resize(p.norm_elems);
        std::vector<uint8_t> stage(1u << 20);
        out.engram_table.StreamProjection(
            engram_slot, stage.data(), stage.size(),
            [&](size_t pos, const uint16_t* half, size_t n) {
              for (size_t i = 0; i < n; ++i) lin.weight_f32[pos + i] = crucible::exl3_host::HalfBitsToF32(half[i]);
            },
            [&](bool query, size_t pos, const float* data, size_t n) {
              std::memcpy((query ? hl.engram.q_weight : hl.engram.k_weight).data() + pos, data, n * sizeof(float));
            });
      } else {
        hl.engram.wkv = pack_detail::LoadLinear(ck, lp + ".engram.wkv", g.EngramConcatDim(),
                                                g.hidden_size * (g.hc_mult + 1));
        hl.engram.q_weight = pack_detail::LoadTensorF32(ck, lp + ".engram.q_weight", {g.hc_mult, g.hidden_size});
        hl.engram.k_weight = pack_detail::LoadTensorF32(ck, lp + ".engram.k_weight", {g.hc_mult, g.hidden_size});
      }
    }

    hl.gate_proj = pack_detail::LoadLinear(ck, fp + ".gate", g.hidden_size, g.n_routed_experts);
    hl.gate_bias = pack_detail::LoadTensorF32(
        ck, pack_detail::PickName(ck, fp + ".gate.bias", fp + ".gate.e_score_correction_bias"), {g.n_routed_experts});
    if (ck.Has(fp + ".gate.bias_vl")) {
      hl.gate_bias_vl = pack_detail::LoadTensorF32(ck, fp + ".gate.bias_vl", {g.n_routed_experts});
    }
    hl.experts.resize(static_cast<size_t>(g.n_routed_experts));
    for (int e = 0; e < g.n_routed_experts; ++e) {
      hl.experts[static_cast<size_t>(e)] =
          pack_detail::LoadExpert(ck, fp + ".experts." + std::to_string(e), g.hidden_size, g.moe_intermediate_size);
    }
    if (g.n_shared_experts > 0) {
      hl.shared_expert =
          pack_detail::LoadExpert(ck, fp + ".shared_experts", g.hidden_size, g.moe_intermediate_size * g.n_shared_experts);
    }
  }

  if (include_vision) {
    out.vision = pack_detail::LoadHostVisionWeights(ck, out.cfg);
  }

  return out;
}

}  // namespace crucible::deepseekv41
