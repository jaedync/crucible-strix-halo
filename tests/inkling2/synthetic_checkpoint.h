// Synthetic kInkling2Tiny target and MTP checkpoints for the host and GPU plugin tests.
#pragma once

#include "../../engine/model/inkling2/geometry.h"
#include "../../engine/model/inkling2/mtp_geometry.h"
#include "../../engine/model/inkling2/tensors.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkling2_test {

namespace fs = std::filesystem;
using namespace crucible::inkling2;

struct TensorBlob {
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

inline uint16_t F32ToBf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return uint16_t(u >> 16);
}

inline TensorBlob MakeBf16Blob(const std::vector<int64_t>& shape, uint32_t seed, float scale = 0.05f) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  TensorBlob b{"BF16", shape, std::vector<uint8_t>(n * 2)};
  uint32_t s = seed ? seed : 1u;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float v = (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * scale;
    const uint16_t bf = F32ToBf16(v);
    std::memcpy(b.bytes.data() + i * 2, &bf, 2);
  }
  return b;
}

inline TensorBlob MakeConstBf16(const std::vector<int64_t>& shape, float val) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  TensorBlob b{"BF16", shape, std::vector<uint8_t>(n * 2)};
  const uint16_t bf = F32ToBf16(val);
  for (size_t i = 0; i < n; ++i) std::memcpy(b.bytes.data() + i * 2, &bf, 2);
  return b;
}

enum class Experts { Random, Nvfp4, Expanded };

inline void WriteSyntheticTinyCheckpoint(const fs::path& dir, Experts format = Experts::Random) {
  fs::create_directories(dir);
  const auto& g = kInkling2Tiny;
  const int d = g.hidden;
  const int qd = g.q_heads * g.head_dim;
  const int kvd = g.kv_heads * g.head_dim;
  const int rd = g.q_heads * g.d_rel;

  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "model_type": "inkling2_loop",
      "text_config": {
        "model_type": "inkling2_loop",
        "hidden_size": 32,
        "num_hidden_layers": 8,
        "model_max_length": 64
      }
    })";
  }

  std::map<std::string, TensorBlob> t;
  t["model.llm.embed.weight"] = MakeBf16Blob({g.vocab, d}, 1, 0.1f);
  t["model.llm.embed_norm.weight"] = MakeConstBf16({d}, 1.0f);
  t["model.llm.norm.weight"] = MakeConstBf16({d}, 1.0f);
  t["model.llm.unembed.weight"] = MakeBf16Blob({g.unpadded_vocab, d}, 2, 0.1f);
  t["model.llm.attn_res.output_query"] = MakeBf16Blob({d}, 3, 0.05f);
  t["model.llm.middle_cycle_cross_pass_queries"] = MakeBf16Blob({2 * g.LoopLen(), d}, 4, 0.05f);
  t["model.llm.middle_cycle_cross_pass_kv_queries"] = MakeBf16Blob({2 * g.LoopLen(), d}, 5, 0.05f);

  for (int l = 0; l < g.layers; ++l) {
    const std::string lp = "model.llm.layers." + std::to_string(l) + ".";
    const uint32_t seed = uint32_t(100 + l * 41);
    t["model.llm.attn_res.mlp_queries." + std::to_string(l)] = MakeBf16Blob({d}, seed + 1);
    if (l > 0) {
      const std::string qn = "model.llm.attn_res.attn_queries." + std::to_string(AttnQueryIndexForLayer(l));
      t[qn] = g.IsFullAttn(l) ? MakeBf16Blob({3, d}, seed + 2) : MakeBf16Blob({d}, seed + 2);
    }
    t[lp + "attn.wq_du.weight"] = MakeBf16Blob({qd, d}, seed + 3);
    t[lp + "attn.wk_dv.weight"] = MakeBf16Blob({kvd, d}, seed + 4);
    t[lp + "attn.wv_dv.weight"] = MakeBf16Blob({kvd, d}, seed + 5);
    t[lp + "attn.wo_ud.weight"] = MakeBf16Blob({d, qd}, seed + 6);
    t[lp + "attn.gate_attn.weight"] = MakeBf16Blob({qd, d}, seed + 7);
    t[lp + "attn.wr_du.weight"] = MakeBf16Blob({rd, d}, seed + 8);
    t[lp + "attn.attn_sink_proj.weight"] = MakeBf16Blob({g.q_heads, d}, seed + 9);
    t[lp + "attn.q_l2_clip.scale"] = MakeConstBf16({g.q_heads, g.head_dim}, 1.0f);
    t[lp + "attn.rel_l2_clip.scale"] = MakeConstBf16({g.q_heads, g.d_rel}, 1.0f);
    const int rel_ext = g.IsFullAttn(l) ? g.rel_extent : g.sliding_window;
    t[lp + "attn.rel_logits_proj.proj"] = MakeBf16Blob({g.d_rel, rel_ext}, seed + 10);
    if (g.IsFullAttn(l)) {
      t[lp + "attn.k_sconv.static_w"] = MakeBf16Blob({g.sconv_kernel, kvd}, seed + 11);
      t[lp + "attn.k_sconv.weight_proj"] = MakeBf16Blob({g.kv_heads * g.sconv_kernel, d}, seed + 12);
      t[lp + "attn.v_sconv.static_w"] = MakeBf16Blob({g.sconv_kernel, kvd}, seed + 13);
      t[lp + "attn.v_sconv.weight_proj"] = MakeBf16Blob({g.kv_heads * g.sconv_kernel, d}, seed + 14);
      t[lp + "q_input_norm.weight"] = MakeConstBf16({d}, 1.0f);
      t[lp + "k_input_norm.weight"] = MakeConstBf16({d}, 1.0f);
      t[lp + "v_input_norm.weight"] = MakeConstBf16({d}, 1.0f);
    } else {
      t[lp + "attn.k_sconv.weight"] = MakeBf16Blob({kvd, 1, g.sconv_kernel}, seed + 11);
      t[lp + "attn.v_sconv.weight"] = MakeBf16Blob({kvd, 1, g.sconv_kernel}, seed + 12);
      t[lp + "attn_norm.weight"] = MakeConstBf16({d}, 1.0f);
    }
    t[lp + "attn_sconv.weight"] = MakeBf16Blob({d, 1, g.sconv_kernel}, seed + 15);
    t[lp + "mlp_norm.weight"] = MakeConstBf16({d}, 1.0f);
    t[lp + "mlp_sconv.weight"] = MakeBf16Blob({d, 1, g.sconv_kernel}, seed + 16);
    t[lp + "mlp.gate.weight"] = MakeBf16Blob({g.n_experts, d}, seed + 17);
    t[lp + "mlp.gate.bias"] = MakeBf16Blob({g.n_experts}, seed + 18);
    t[lp + "mlp.experts.w13_weight"] = MakeBf16Blob({g.n_experts, 2 * g.moe_inter, d}, seed + 19);
    t[lp + "mlp.experts.w2_weight"] = MakeBf16Blob({g.n_experts, d, g.moe_inter}, seed + 20);
    if (format != Experts::Random) {
      for (const char* key : {"w13_weight", "w2_weight"}) {
        const auto name = lp + "mlp.experts." + key;
        auto& tensor = t.at(name);
        const int64_t rows = tensor.shape[1], cols = tensor.shape[2];
        const size_t count = size_t(g.n_experts) * rows * cols;
        TensorBlob packed{"U8", {g.n_experts, rows, cols / 2}, std::vector<uint8_t>(count / 2)};
        for (size_t i = 0; i < packed.bytes.size(); ++i) packed.bytes[i] = uint8_t(i * 71 + i / 11 + seed);
        TensorBlob scales{"F8_E4M3", {g.n_experts, rows, cols / 16}, std::vector<uint8_t>(count / 16, 0x38)};
        if (format == Experts::Nvfp4) {
          tensor = std::move(packed);
          t[name + "_scale"] = std::move(scales);
          t[name + "_amax"] = MakeConstBf16({g.n_experts}, 1.0f);
          t[name + "_outer_scale_denominator"] = MakeConstBf16({1}, 64.0f);
        } else {
          std::vector<float> expanded(count);
          crucible::inkling2::DequantizeNvfp4Expert(packed.bytes.data(), scales.bytes.data(), 1, 64,
                                                    int(rows * g.n_experts), int(cols), expanded.data());
          for (size_t i = 0; i < count; ++i) {
            const auto v = F32ToBf16(expanded[i]);
            std::memcpy(tensor.bytes.data() + 2 * i, &v, 2);
          }
        }
      }
    }
    if (g.IsLoopLayer(l)) {
      for (const char* tag : {"attn", "k", "v", "mlp"}) {
        const std::string cp = lp + "controllers." + tag + ".";
        t[cp + "down_weight"] = MakeBf16Blob({g.loop_gate_rank, 2 * d}, seed + 21);
        t[cp + "gain_weight"] = MakeBf16Blob({d, g.loop_gate_rank}, seed + 22);
        t[cp + "forget_weight"] = MakeBf16Blob({d, g.loop_gate_rank}, seed + 23);
      }
    }
  }

  std::string hdr = "{";
  std::string wmap = "{\"weight_map\":{";
  size_t offset = 0;
  bool first = true;
  for (const auto& [name, blob] : t) {
    if (!first) {
      hdr += ",";
      wmap += ",";
    }
    first = false;
    const size_t end = offset + blob.bytes.size();
    hdr += "\"" + name + "\":{\"dtype\":\"" + blob.dtype + "\",\"shape\":[";
    for (size_t i = 0; i < blob.shape.size(); ++i) {
      if (i) hdr += ",";
      hdr += std::to_string(blob.shape[i]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
    wmap += "\"" + name + "\":\"model.safetensors\"";
    offset = end;
  }
  hdr += "}";
  wmap += "}}";

  std::ofstream sf(dir / "model.safetensors", std::ios::binary);
  const uint64_t hdr_len = uint64_t(hdr.size());
  sf.write(reinterpret_cast<const char*>(&hdr_len), 8);
  sf.write(hdr.data(), std::streamsize(hdr.size()));
  for (const auto& [_, blob] : t) {
    sf.write(reinterpret_cast<const char*>(blob.bytes.data()), std::streamsize(blob.bytes.size()));
  }
  std::ofstream idx(dir / "model.safetensors.index.json", std::ios::binary);
  idx << wmap;
}

inline void WriteSyntheticTinyMtpSidecar(const fs::path& dir, bool corrupt_config = false, bool short_mask = false,
                                         bool indexed = false) {
  const auto& mg = kInkling2TinyMtp;
  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "model_type": "inkling2_loop",
      "text_config": {
        "model_type": "inkling2_loop",
        "hidden_size": 32,
        "num_hidden_layers": 8,
        "model_max_length": 64,
        "vocab_size": 48,
        "unpadded_vocab_size": 40
      },
      "mtp_config": {
        "hidden_size": )"
        << (corrupt_config ? 64 : mg.hidden) << R"(,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 64,
        "block_size": 4,
        "target_layer_ids": [2, 6, 10, 16],
        "local_layer_ids": [0, 2],
        "sliding_window_size": 6,
        "markov_rank": 16,
        "markov_head_type": "rnn_hidden",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 64
      }
    })";
  }

  std::map<std::string, TensorBlob> t;
  const int d = mg.hidden;
  const int qd = mg.q_heads * mg.head_dim;
  const int kvd = mg.kv_heads * mg.head_dim;
  const int inter = mg.intermediate;
  const int r = mg.markov_rank;

  t["fuse_weight"] = MakeBf16Blob({mg.layers + 1, mg.num_taps}, 711, 0.2f);
  t["mask_embed"] = MakeBf16Blob({short_mask ? d - 1 : d}, 712, 0.1f);
  t["norm.weight"] = MakeConstBf16({d}, 1.0f);
  for (int l = 0; l < mg.layers; ++l) {
    const std::string lp = "layers." + std::to_string(l) + ".";
    const uint32_t seed = uint32_t(800 + l * 31);
    t[lp + "input_layernorm.weight"] = MakeConstBf16({d}, 1.0f);
    t[lp + "dflare_norm.weight"] = MakeConstBf16({d}, 1.0f);
    t[lp + "post_attention_layernorm.weight"] = MakeConstBf16({d}, 1.0f);
    t[lp + "self_attn.q_norm.weight"] = MakeConstBf16({mg.head_dim}, 1.0f);
    t[lp + "self_attn.k_norm.weight"] = MakeConstBf16({mg.head_dim}, 1.0f);
    t[lp + "self_attn.k_norm_ctx.weight"] = MakeConstBf16({mg.head_dim}, 1.0f);
    t[lp + "self_attn.q_proj.weight"] = MakeBf16Blob({qd, d}, seed + 1);
    t[lp + "self_attn.k_proj.weight"] = MakeBf16Blob({kvd, d}, seed + 2);
    t[lp + "self_attn.v_proj.weight"] = MakeBf16Blob({kvd, d}, seed + 3);
    t[lp + "self_attn.o_proj.weight"] = MakeBf16Blob({d, qd}, seed + 4);
    t[lp + "self_attn.k_proj_ctx.weight"] = MakeBf16Blob({kvd, d}, seed + 5);
    t[lp + "self_attn.v_proj_ctx.weight"] = MakeBf16Blob({kvd, d}, seed + 6);
    t[lp + "mlp.gate_proj.weight"] = MakeBf16Blob({inter, d}, seed + 7);
    t[lp + "mlp.up_proj.weight"] = MakeBf16Blob({inter, d}, seed + 8);
    t[lp + "mlp.down_proj.weight"] = MakeBf16Blob({d, inter}, seed + 9);
  }
  t["markov_head.dflare_norm.weight"] = MakeConstBf16({d}, 1.0f);
  t["markov_head.markov_w1.weight"] = MakeBf16Blob({mg.vocab, r}, 901, 0.1f);
  t["markov_head.rnn_proj.weight"] = MakeBf16Blob({mg.RnnProjOutDim(), mg.RnnProjInDim()}, 902, 0.05f);
  t["markov_head.rnn_proj.bias"] = MakeBf16Blob({mg.RnnProjOutDim()}, 903, 0.02f);
  t["markov_head.hidden_out.weight"] = MakeBf16Blob({d, r}, 904, 0.05f);
  t["markov_head.hidden_out.bias"] = MakeBf16Blob({d}, 905, 0.02f);

  std::string hdr = "{";
  size_t offset = 0;
  bool first = true;
  for (const auto& [name, blob] : t) {
    if (!first) hdr += ",";
    first = false;
    const size_t end = offset + blob.bytes.size();
    hdr += "\"" + name + "\":{\"dtype\":\"" + blob.dtype + "\",\"shape\":[";
    for (size_t i = 0; i < blob.shape.size(); ++i) {
      if (i) hdr += ",";
      hdr += std::to_string(blob.shape[i]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
    offset = end;
  }
  hdr += "}";

  const char* shard = indexed ? "model-00002.safetensors" : "mtp.safetensors";
  if (indexed) {
    const auto path = dir / "model.safetensors.index.json";
    std::ifstream input(path);
    std::string index;
    std::getline(input, index);
    if (!index.ends_with("}}")) throw std::runtime_error("synthetic checkpoint: unexpected index");
    index.resize(index.size() - 2);
    for (const auto& [key, blob] : t) index += ",\"" + key + "\":\"" + shard + "\"";
    std::ofstream(path) << index << "}}";
  }
  std::ofstream sf(dir / shard, std::ios::binary);
  const uint64_t hdr_len = uint64_t(hdr.size());
  sf.write(reinterpret_cast<const char*>(&hdr_len), 8);
  sf.write(hdr.data(), std::streamsize(hdr.size()));
  for (const auto& [_, blob] : t) {
    sf.write(reinterpret_cast<const char*>(blob.bytes.data()), std::streamsize(blob.bytes.size()));
  }
}

}  // namespace inkling2_test
