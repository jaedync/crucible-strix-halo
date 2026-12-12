// Shared safetensors fixture. Both the host validator and HIP upload read the same on-disk layout.
#pragma once

#include "../../engine/model/inkling2/pack_reader.h"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <map>

namespace fs = std::filesystem;
namespace ink = crucible::inkling2;

namespace {
uint16_t F32ToF16(float f) {
  _Float16 h = static_cast<_Float16>(f);
  uint16_t u = 0;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

uint16_t F32ToBf16(float f) { return crucible::EmbedF32ToBf16Rne(f); }

struct RawTensor {
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

template <typename T>
RawTensor MakeTensor(const std::string& dtype, std::vector<int64_t> shape, const std::vector<T>& data) {
  RawTensor t{dtype, std::move(shape), {}};
  t.bytes.resize(data.size() * sizeof(T));
  if (!data.empty()) std::memcpy(t.bytes.data(), data.data(), t.bytes.size());
  return t;
}

RawTensor MakeZeros(const std::string& dtype, std::vector<int64_t> shape) {
  size_t elems = 1;
  for (int64_t d : shape) elems *= size_t(d);
  size_t bpe = 4;
  if (dtype == "F16" || dtype == "BF16" || dtype == "I16") bpe = 2;
  else if (dtype == "U8" || dtype == "F8_E4M3") bpe = 1;
  return RawTensor{dtype, std::move(shape), std::vector<uint8_t>(elems * bpe, 0)};
}

void WriteSafetensors(const fs::path& path, const std::map<std::string, RawTensor>& tensors) {
  std::string hdr = "{";
  uint64_t off = 0;
  bool first = true;
  for (const auto& [name, t] : tensors) {
    if (!first) hdr += ",";
    first = false;
    hdr += "\"" + name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
      if (i) hdr += ",";
      hdr += std::to_string(t.shape[i]);
    }
    const uint64_t end = off + t.bytes.size();
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
    off = end;
  }
  hdr += "}";
  std::ofstream out(path, std::ios::binary);
  const uint64_t hlen = hdr.size();
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), std::streamsize(hdr.size()));
  for (const auto& [_, t] : tensors) {
    if (!t.bytes.empty()) out.write(reinterpret_cast<const char*>(t.bytes.data()), std::streamsize(t.bytes.size()));
  }
  assert(out.good());
}

void WriteIndex(const fs::path& dir, const std::string& shard, const std::map<std::string, RawTensor>& tensors) {
  std::string json = "{\"weight_map\":{";
  bool first = true;
  for (const auto& [name, _] : tensors) {
    if (!first) json += ",";
    first = false;
    json += "\"" + name + "\":\"" + shard + "\"";
  }
  json += "}}";
  std::ofstream out(dir / "model.safetensors.index.json", std::ios::binary);
  out << json;
  assert(out.good());
}

void AddExl3Linear(std::map<std::string, RawTensor>& m, const std::string& prefix, int in_dim, int out_dim, int k,
                   uint32_t marker = ink::kExl3Mul1Marker) {
  assert(in_dim % 16 == 0 && out_dim % 16 == 0);
  m[prefix + ".trellis"] = MakeZeros("I16", {in_dim / 16, out_dim / 16, 16 * k});
  m[prefix + ".suh"] = MakeZeros("F16", {in_dim});
  m[prefix + ".svh"] = MakeZeros("F16", {out_dim});
  int32_t mk = 0;
  std::memcpy(&mk, &marker, sizeof(mk));
  m[prefix + ".mul1"] = MakeTensor<int32_t>("I32", {}, {mk});
}

// Build a minimal valid kExl3Mul1 pack matching g (with quantized or BF16 embed, padded unembed, F16 strict tensors).
std::map<std::string, RawTensor> BuildSyntheticExl3Pack(const ink::Inkling2Geometry& g, bool quant_embed,
                                                        int unembed_out_dim, int exp_k = 4) {
  std::map<std::string, RawTensor> m;
  if (quant_embed) {
    const int groups = crucible::EmbedTrellisGroups(g.hidden);
    m["model.llm.embed.trellis"] = MakeZeros("I16", {g.vocab, crucible::EmbedTrellisRowWords(groups, 6)});
    m["model.llm.embed.signs"] = MakeZeros("F16", {groups, crucible::kEmbedGroupDim});
  } else {
    m["model.llm.embed.weight"] = MakeZeros("BF16", {g.vocab, g.hidden});
  }
  m["model.llm.embed_norm.weight"] = MakeTensor<uint16_t>("BF16", {g.hidden}, std::vector<uint16_t>(size_t(g.hidden), F32ToBf16(1.0f)));
  m["model.llm.norm.weight"] = MakeZeros("BF16", {g.hidden});
  AddExl3Linear(m, "model.llm.unembed", g.hidden, unembed_out_dim, 6);

  m["model.llm.attn_res.output_query"] = MakeZeros("F32", {g.hidden});
  for (int l = 0; l < g.layers; ++l) {
    m["model.llm.attn_res.mlp_queries." + std::to_string(l)] = MakeZeros("F32", {g.hidden});
    if (l > 0) {
      const int qi = ink::AttnQueryIndexForLayer(l);
      if (g.IsFullAttn(l)) {
        m["model.llm.attn_res.attn_queries." + std::to_string(qi)] = MakeZeros("F32", {3, g.hidden});
      } else {
        m["model.llm.attn_res.attn_queries." + std::to_string(qi)] = MakeZeros("F32", {g.hidden});
      }
    }
  }
  m["model.llm.middle_cycle_cross_pass_queries"] = MakeZeros("F32", {2 * g.LoopLen(), g.hidden});
  m["model.llm.middle_cycle_cross_pass_kv_queries"] = MakeZeros("F32", {2 * g.LoopLen(), g.hidden});

  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const int r_dim = g.q_heads * g.d_rel;
  for (int l = 0; l < g.layers; ++l) {
    const std::string lp = "model.llm.layers." + std::to_string(l) + ".";
    AddExl3Linear(m, lp + "attn.wq_du", g.hidden, q_dim, 8);
    AddExl3Linear(m, lp + "attn.wk_dv", g.hidden, kv_dim, 8);
    AddExl3Linear(m, lp + "attn.wv_dv", g.hidden, kv_dim, 8);
    AddExl3Linear(m, lp + "attn.wo_ud", q_dim, g.hidden, 8);
    AddExl3Linear(m, lp + "attn.gate_attn", g.hidden, q_dim, 8);
    AddExl3Linear(m, lp + "attn.wr_du", g.hidden, r_dim, 8);
    m[lp + "attn.attn_sink_proj.weight"] = MakeZeros("F16", {g.q_heads, g.hidden});
    m[lp + "attn.q_l2_clip.scale"] = MakeZeros("F16", {g.q_heads, g.head_dim});
    m[lp + "attn.rel_l2_clip.scale"] = MakeZeros("F16", {g.q_heads, g.d_rel});
    const int rel_ext = g.IsFullAttn(l) ? g.rel_extent : g.sliding_window;
    m[lp + "attn.rel_logits_proj.proj"] = MakeZeros("F16", {g.d_rel, rel_ext});
    if (g.IsFullAttn(l)) {
      m[lp + "attn.k_sconv.static_w"] = MakeZeros("F16", {g.sconv_kernel, kv_dim});
      m[lp + "attn.k_sconv.weight_proj"] = MakeZeros("F16", {g.kv_heads * g.sconv_kernel, g.hidden});
      m[lp + "attn.v_sconv.static_w"] = MakeZeros("F16", {g.sconv_kernel, kv_dim});
      m[lp + "attn.v_sconv.weight_proj"] = MakeZeros("F16", {g.kv_heads * g.sconv_kernel, g.hidden});
      m[lp + "q_input_norm.weight"] = MakeZeros("BF16", {g.hidden});
      m[lp + "k_input_norm.weight"] = MakeZeros("BF16", {g.hidden});
      m[lp + "v_input_norm.weight"] = MakeZeros("BF16", {g.hidden});
    } else {
      m[lp + "attn.k_sconv.weight"] = MakeZeros("F16", {kv_dim, 1, g.sconv_kernel});
      m[lp + "attn.v_sconv.weight"] = MakeZeros("F16", {kv_dim, 1, g.sconv_kernel});
      m[lp + "attn_norm.weight"] = MakeZeros("BF16", {g.hidden});
    }
    m[lp + "attn_sconv.weight"] = MakeZeros("F16", {g.hidden, 1, g.sconv_kernel});
    m[lp + "mlp_norm.weight"] = MakeZeros("BF16", {g.hidden});
    m[lp + "mlp_sconv.weight"] = MakeZeros("F16", {g.hidden, 1, g.sconv_kernel});
    // Use F16 for mlp.gate.bias / weight (as turboderp does) to verify F16->F32 upcast.
    std::vector<uint16_t> bias_f16(size_t(g.n_experts), F32ToF16(0.25f));
    m[lp + "mlp.gate.bias"] = MakeTensor<uint16_t>("F16", {g.n_experts}, bias_f16);
    m[lp + "mlp.gate.weight"] = MakeZeros("F16", {g.n_experts, g.hidden});
    for (int e = 0; e < g.n_experts; ++e) {
      const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
      AddExl3Linear(m, ep + "gate_proj", g.hidden, g.moe_inter, exp_k);
      AddExl3Linear(m, ep + "up_proj", g.hidden, g.moe_inter, exp_k);
      AddExl3Linear(m, ep + "down_proj", g.moe_inter, g.hidden, exp_k);
    }
    if (g.IsLoopLayer(l)) {
      for (const char* tag : {"attn", "k", "v", "mlp"}) {
        const std::string cp = lp + "controllers." + tag + ".";
        m[cp + "down_weight"] = MakeZeros("F16", {g.loop_gate_rank, 2 * g.hidden});
        m[cp + "gain_weight"] = MakeZeros("F16", {g.hidden, g.loop_gate_rank});
        m[cp + "forget_weight"] = MakeZeros("F16", {g.hidden, g.loop_gate_rank});
      }
    }
  }
  return m;
}
}  // namespace
