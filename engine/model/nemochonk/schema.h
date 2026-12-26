#pragma once

#include "../../layers/moe_routing_config.h"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace crucible::nemochonk {
inline constexpr std::string_view kPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
inline constexpr int kWidth = 3072, kVocab = 262144, kNemoContext = 1 << 20;
inline constexpr int kDenseWidth = 4*kWidth, kVisionInner = 3*2048;
inline constexpr int kExperts = 512, kTop = 10, kLatent = 768, kInner = 4096;
inline constexpr int kMaxRouteK = std::min(kMaxRuntimeMoeTopK,kExperts);
struct MoeRoute {
  int top_k = kTop;
  bool alpha_norm = false;
  bool bias = false;
  bool operator==(const MoeRoute&) const = default;
  constexpr bool NonNative() const noexcept { return top_k != kTop || bias; }
};
inline constexpr int kMaxSlots = 16;
inline constexpr int kGdp = 32, kDsa = 8, kMoe = 28, kExactChunk = 256;
#if defined(NEMOCHONK_PREFILL_16K)
inline constexpr int kPromptRows = 16384;
#elif defined(NEMOCHONK_WIDE_PREFILL)
inline constexpr int kPromptRows = 8192;
#else
inline constexpr int kPromptRows = 4096;
#endif
inline constexpr auto kWorkspaceBudget = (5ULL * (128ULL << 20)) + (kPromptRows-4096)*96ULL*1024;
#ifdef __HIPCC__
static constexpr int kChunk = kPromptRows;
#else
static constexpr int kChunk = kExactChunk;
#endif
// The batch-v1 client negotiates a 16-row grid. A native pass can cover multiple grid units.
inline constexpr int kPrefillGrid = 16;
static_assert(kChunk % kPrefillGrid == 0);
inline constexpr uint64_t kResident = 59944695040ULL;
inline constexpr uint64_t kPackedResident = 52712878784ULL;
inline constexpr uint64_t kTables = (kMoe + 1) * 4 * kExperts * sizeof(void*);
inline constexpr uint64_t Aligned(uint64_t bytes) { return (bytes + 255) & ~uint64_t(255); }

// Only trusted geometry defines allocation sizes. File dimensions are compared, never multiplied.
struct Tensor {
  std::string dtype;
  std::vector<int64_t> shape;
  bool resident = true;
  uint64_t Bytes() const {
    uint64_t bytes = dtype == "BF16" ? 2 : dtype == "U8" ? 1 : 4;
    for (auto d : shape) bytes *= d;
    return bytes;
  }
};
using Layout = std::unordered_map<std::string, Tensor>;

namespace schema {
struct Group {
  Layout& tensors;
  std::string prefix;
  bool resident = true;
  void Add(const std::string& key, std::vector<int64_t> dims, const char* dtype = "BF16") const {
    if (!tensors.emplace(prefix + key, Tensor{dtype, std::move(dims), resident}).second)
      throw std::logic_error("duplicate NemoChonk schema key");
  }
  void Dense(const std::string& name, int rows, int cols) const {
    Add(name + ".weight", {rows, cols});
    Add(name + ".qscale_weight", {rows, cols / 32}, "F32");
  }
  void Connection(const std::string& name) const {
    Add(name + "_norm.weight", {kWidth});
    Add(name + "_connection.reader.read_logit", {3});
    Add(name + "_connection.writer.write_logit", {3});
    Add(name + "_connection.writer.discount.retention_logit", {3});
  }
  void Gdp() const {
    for (auto [name, size] : {std::pair{"q",3072}, {"k",9216}, {"v",4608}}) {
      Add(std::string("w") + name + ".weight", {size,kWidth});
      Add(std::string(name) + "_conv1d.weight", {size,4});
    }
    Add("w_beta.weight", {72,kWidth});
    Add("w_decay.weight", {24,kWidth});
    Add("decay.A_log", {24});
    Add("decay.dt_bias", {24});
    Add("wo_gate.weight", {1536,kWidth});
    Add("o_norm.weight", {1536});
    Add("wo.weight", {kWidth,1536});
  }
  void Dsa() const {
    Dense("wq", 4096,kWidth);
    Dense("wk", 256,kWidth);
    Dense("wv", 256,kWidth);
    Dense("wo", kWidth,4096);
    Dense("indexer.wq_b", 512,kWidth);
    Add("indexer.wk.weight", {128,kWidth});
    Add("indexer.weights_proj.weight", {4,kWidth});
    for (std::string suffix : {".weight", ".bias"}) {
      Add("indexer.q_input_norm" + suffix, {kWidth});
      Add("indexer.k_norm" + suffix, {128});
    }
  }
  void Moe() const {
    Add("gate.weight", {kExperts,kWidth});
    Add("router_biases", {kExperts}, "F32");
    Add("shortcut_moe_pre_norm.weight", {kWidth});
    Add("routed_expert_down_proj.weight", {kLatent,kWidth});
    Add("routed_expert_norm.weight", {kLatent});
    Add("routed_expert_up_proj.weight", {kWidth,kLatent});
    Dense("shared_experts.w1", kInner,kWidth);
    Dense("shared_experts.w2", kWidth,kInner);
    for (int i = 0; i < kExperts; ++i) {
      auto expert = "experts." + std::to_string(i);
      Add(expert + ".w1.weight", {kInner,kLatent/2}, "U8");
      Add(expert + ".w1.weight_scale", {kInner,kLatent/32}, "U8");
      Add(expert + ".w2.weight", {kLatent,kInner/2}, "U8");
      Add(expert + ".w2.weight_scale", {kLatent,kInner/32}, "U8");
    }
  }
};

inline bool IsVisionTensor(std::string_view name) noexcept {
  return name.starts_with("vision_encoder.") || name.starts_with("patch_merger.") ||
         name.starts_with("pre_mm_projector_norm.") || name.starts_with("vision_language_adapter.");
}

inline void Vision(Layout& tensors, bool resident = false) {
  Group root{tensors, "", resident};
  root.Add("vision_encoder.ln_pre.weight", {2048});
  root.Add("vision_encoder.patch_conv.weight", {2048,3,14,14});
  root.Add("patch_merger.merging_layer.weight", {2048,8192});
  root.Add("pre_mm_projector_norm.weight", {2048});
  root.Add("vision_language_adapter.w_in.weight", {3072,2048});
  root.Add("vision_language_adapter.w_out.weight", {3072,3072});
  for (int i = 0; i < 30; ++i) {
    Group layer{tensors, "vision_encoder.transformer.layers." + std::to_string(i) + ".", resident};
    for (std::string w : {"wq","wk","wv","wo"}) layer.Add("attention." + w + ".weight", {2048,2048});
    layer.Add("attention_norm.weight", {2048});
    layer.Add("ffn_norm.weight", {2048});
    layer.Add("feed_forward.w1.weight", {kVisionInner,2048});
    layer.Add("feed_forward.w2.weight", {2048,kVisionInner});
    layer.Add("feed_forward.w3.weight", {kVisionInner,2048});
  }
}
}  // namespace schema

inline Layout Schema(bool vision = false, bool raw_bf16 = false) {
  Layout tensors;
  schema::Group root{tensors, ""};
  root.Add("tok_embeddings.weight", {kVocab,kWidth});
  root.Add("output.weight", {kVocab,kWidth});
  root.Add("wide_residual_readout.read_logit", {3});
  for (std::string name : {"norm", "mtp_norm", "mtp_norm_e", "mtp_norm_h"})
    root.Add(name + ".weight", {kWidth});
  root.Dense("mtp_linear", kWidth,2*kWidth);
  schema::Group draft{tensors, "mtp_layers.0."};
  draft.Add("attention_norm.weight", {kWidth});
  draft.Add("ffn_norm.weight", {kWidth});
  draft.Moe();
  schema::Group{tensors, draft.prefix + "attention."}.Dsa();
  for (size_t i = 0; i < kPattern.size(); ++i) {
    char kind = kPattern[i];
    // Megatron stores E in the preceding mixer, but gives dense FFNs their own number.
    schema::Group g{tensors, "layers." + std::to_string(kind == 'E' ? i-1 : i) + "."};
    if (kind == 'E' || kind == '-') {
      g.Connection("ffn");
      if (kind == 'E') {
        g.Add("shortcut_moe_reader.read_logit", {3});
        g.Moe();
      } else {
        g.Dense("ffn.ffn.w1", kDenseWidth,kWidth);
        g.Dense("ffn.ffn.w2", kWidth,kDenseWidth);
      }
    } else {
      g.Connection("attention");
      schema::Group mixer{tensors, g.prefix + "attention."};
      if (kind == 'M') mixer.Gdp(); else mixer.Dsa();
    }
  }
  schema::Vision(tensors, vision);
  // Keep the complete shard schema for validation. Only residency changes.
  if (raw_bf16) {
    for (auto& [key, t] : tensors)
      if (key.ends_with(".qscale_weight")) t.resident = false;
  }
  return tensors;
}
}  // namespace crucible::nemochonk
