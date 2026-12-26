#pragma once

#include <functional>
#include <optional>

#include "engram.h"

namespace crucible::hy4flash {

// Widths are integral bits per weight. The last trellis dimension counts 16-bit words per tile.
using Shape = std::vector<int64_t>;
struct TensorSpec {
  std::string name;
  std::string dtype;
  Shape shape;
};
using Visit = std::function<void(const TensorSpec&)>;

class WeightSchema {
  struct AttentionBits { int qa, qb, kva, output, gate; };
  struct MlpBits { int gate, up, down; };
  static constexpr AttentionBits draft_attn[] = {
    {3, 4, 8, 7, 3}, {3, 3, 8, 3, 3}, {3, 3, 8, 6, 3}, {3, 3, 4, 6, 6}, {3, 4, 4, 3, 3}};
  static constexpr MlpBits draft_mlp[] = {
    {3, 3, 3}, {3, 3, 6}, {3, 7, 5}, {3, 3, 3}, {3, 3, 7}};
 public:
  explicit WeightSchema(Visit visitor, bool official_draft = false)
      : visit_(std::move(visitor)), dense_(official_draft) {}

  // The two pinned manifests use these fixture widths. Pack validation reads each real width below.
  void Backbone(bool honkware = false) const {
    const int high = honkware ? 8 : 6;
    const int dense_bits = honkware ? 6 : 5;
    Tensor("model.embed_tokens.weight", "BF16", {kVocab, kHidden});
    Tensor("model.hc_head.hc_head_fn", "F32", {kStreams, kStreams * kHidden});
    Tensor("model.hc_head.hc_head_base", "F32", {4});
    Tensor("model.hc_head.hc_head_scale", "F32", {1});
    Tensor("model.norm.weight", "BF16", {kHidden});
    Linear("lm_head", kHidden, kVocab, 6);
    for (int i = 0; i < kLayers; ++i) {
      const auto p = "model.layers." + std::to_string(i) + ".";
      for (auto suffix : {"hc_attn_layer.hc_pre.", "hc_mlp_layer.hc_pre."}) {
        Tensor(p + suffix + "hc_fn", "F32", {2 * kStreams, kStreams * kHidden});
        Tensor(p + suffix + "hc_base", "F32", {8});
        Tensor(p + suffix + "hc_scale", "F32", {2});
      }
      Attention(p, Sparse(i) ? kHeadsSparse : kHeadsSwa, {high, 6, high, 6, 6});
      if (Sparse(i)) Indexer(p + "self_attn.compressed_indexer.", high);
      if (i) Experts(p + "mlp.", high, honkware && (i <= 2 || i == 41) ? 5 : 4);
      else {
        Mlp(p + "mlp.", kHidden, kDenseInter, {dense_bits, dense_bits, dense_bits});
        Tensor(p + "mlp.post_fc2_norm.weight", "BF16", {kHidden});
      }
    }
    for (int i : kEngramLayers) Engram("model.layers." + std::to_string(i) + ".engram_layer.");
    Vision();
  }

  void Draft() const {
    const std::string p = "model.dfly_layers.";
    for (int i = 0; i < 5; ++i) {
      const auto layer = p + std::to_string(i) + ".";
      Attention(layer, 32, draft_attn[i]);
      Mlp(layer + "mlp.", kHidden, kDflyInter, draft_mlp[i]);
    }
    const auto fusion = p + "mtp_fusion.";
    for (auto gate : {"gate", "gate1", "gate2"}) Tensor(fusion + gate, "F32", {kHidden});
    for (auto n : {"enorm", "hnorm"}) Tensor(fusion + n + ".weight", "BF16", {kHidden});
    Linear(fusion + "eh_proj", 2 * kHidden, kHidden, 6);
    Tensor(p + "final_norm.weight", "BF16", {kHidden});
    const auto lc = p + "logit_correction.";
    for (auto n : {"embed_norm", "hidden_norm"}) Tensor(lc + n + ".weight", "BF16", {kHidden});
    for (auto n : {"gate_proj", "up_proj"}) Linear(lc + n, 2 * kHidden, kHidden, 3);
    Linear(lc + "down_proj", kHidden, kRank, 8);
    Tensor(lc + "out_proj.weight", "F16", {kVocab, kRank});
    Tensor(lc + "slot_scale", "F32", {kSlots});
    Tensor(p + "confidence_head.proj.weight", "F16", {1, kHidden + kRank});
    Tensor(p + "confidence_head.proj.bias", "F16", {1});
  }

 private:
  void Tensor(const std::string& name, const std::string& dtype, const Shape& shape) const {
    visit_({name, dense_ ? "BF16" : dtype, shape});
  }
  void Linear(const std::string& p, int in, int out, int bits) const {
    if (dense_) return Tensor(p + ".weight", "BF16", {out, in});
    const int padded = (out + 127) / 128 * 128;
    Tensor(p + ".trellis", "I16", {in / 16, padded / 16, 16 * bits});
    Tensor(p + ".suh", "F16", {in});
    Tensor(p + ".svh", "F16", {padded});
    Tensor(p + ".mul1", "I32", {});
  }
  void Mlp(const std::string& p, int width, int mid, MlpBits bits) const {
    Linear(p + "gate_proj", width, mid, bits.gate);
    Linear(p + "up_proj", width, mid, bits.up);
    Linear(p + "down_proj", mid, width, bits.down);
  }
  void Experts(const std::string& p, int high, int down) const {
    Tensor(p + "gate.weight", "F16", {kExperts, kHidden});
    Tensor(p + "gate.e_score_correction_bias", "F32", {kExperts});
    Tensor(p + "combine_output_norm.weight", "BF16", {kHidden});
    Linear(p + "routed_expert_down_proj", kHidden, kLatent, high);
    Linear(p + "routed_expert_up_proj", kLatent, kHidden, high);
    Mlp(p + "shared_experts.", kHidden, kMoeInter, {6, 6, 6});
    for (int e = 0; e < kExperts; ++e) Mlp(p + "experts." + std::to_string(e) + ".", kLatent, kMoeInter, {4, 4, down});
  }
  void Attention(const std::string& layer, int heads, AttentionBits bits) const {
    for (auto norm : {"input_layernorm", "post_attention_layernorm", "self_attn.post_proj_norm"})
      Tensor(layer + norm + ".weight", "BF16", {kHidden});
    const auto p = layer + "self_attn.";
    Linear(p + "q_a_proj", kHidden, kQLora, bits.qa);
    Tensor(p + "q_a_layernorm.weight", "BF16", {kQLora});
    Linear(p + "q_b_proj", kQLora, heads * kQkHead, bits.qb);
    Linear(p + "kv_a_proj_with_mqa", kHidden, kKvLora + kRope, bits.kva);
    Tensor(p + "kv_a_layernorm.weight", "BF16", {512});
    Tensor(p + "kv_b_proj.weight", "F16", {heads * (kNope + kVHead), kKvLora});
    Linear(p + "linear_gate", kHidden, heads * kVHead, bits.gate);
    Linear(p + "o_proj", heads * kVHead, kHidden, bits.output);
    Tensor(p + "learnable_sink_param", "F32", {heads});
  }
  void Indexer(const std::string& p, int high) const {
    Linear(p + "query_projection", kQLora, kIdxHeads * kIdxDim, high);
    Tensor(p + "token_key_projection.weight", "F16", {128, kHidden});
    Tensor(p + "token_key_norm.weight", "BF16", {128});
    Tensor(p + "head_weight_projection.weight", "F16", {16, kHidden});
    Tensor(p + "key_norm.weight", "F32", {128});
    Tensor(p + "intra_group_ape", "F32", {4, 128});
    for (auto key : {"key_value_projection.weight", "key_gate_projection.weight"}) Tensor(p + key, "F32", {128, 128});
  }
  void Engram(const std::string& p) const {
    Tensor(p + "lookup_table", "I32", {kVocab});
    Tensor(p + "head_norm.weight", "F16", {kEngramHeads, kChannels});
    Tensor(p + "key_proj.weight", "F16", {kStreams * kHidden, kEngramHeads * kChannels});
    Tensor(p + "key_proj.bias", "F16", {kStreams * kHidden});
    Tensor(p + "value_proj.weight", "F16", {kHidden, kEngramHeads * kChannels});
    Tensor(p + "value_proj.bias", "F16", {kHidden});
    Tensor(p + "unified_pre_gamma", "BF16", {kHidden});
    for (auto name : {"norm_key.weight", "norm_query.weight", "branch_scales"}) Tensor(p + name, "F16", {4, kHidden});
  }
  void Vision() const {
    Tensor("vit.embeddings.patch_embedding.weight", "F16", {1152, 3, 16, 16});
    Tensor("vit.embeddings.patch_embedding.bias", "F16", {1152});
    Tensor("vit.embeddings.position_embedding.weight", "BF16", {16385, 1152});
    for (int i = 0; i < 27; ++i) {
      const auto p = "vit.layers." + std::to_string(i) + ".";
      for (auto norm : {"input_layernorm", "post_attention_layernorm"}) {
        Tensor(p + norm + ".weight", "F16", {1152});
        Tensor(p + norm + ".bias", "F16", {1152});
      }
      for (auto proj : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
        Linear(p + "self_attn." + proj, 1152, 1152, 6);
        Tensor(p + "self_attn." + proj + ".bias", "F16", {1152});
      }
      Linear(p + "mlp.dense_h_to_4h", 1152, 4352, 6);
      Linear(p + "mlp.dense_4h_to_h", 4352, 1152, 6);
      Tensor(p + "mlp.dense_h_to_4h.bias", "F16", {4352});
      Tensor(p + "mlp.dense_4h_to_h.bias", "F16", {1152});
    }
    Tensor("vit.perceive.proj.0.weight", "F16", {4608, 1152, 2, 2});
    Tensor("vit.perceive.proj.0.bias", "F16", {4608});
    Tensor("vit.perceive.proj.2.weight", "F16", {3072, 4608, 1, 1});
    Tensor("vit.perceive.proj.2.bias", "F16", {3072});
    Tensor("vit.perceive.image_newline", "F16", {3072});
    Tensor("vit.perceive.norm.weight", "BF16", {1152});
  }
  Visit visit_;
  bool dense_;
};

inline void CheckTensor(const TensorSpec& spec, const st::TensorInfo& actual) {
  Require(spec.dtype == actual.dtype && spec.shape == actual.shape, spec.name);
}

// bits in config.json is a pack average, not a dispatch key. Only the word count
// may vary. In particular, keep both physical tile axes and the scale shapes strict.
inline int CheckPackTensor(const TensorSpec& spec, const st::TensorInfo& actual) {
  if (!spec.name.ends_with(".trellis")) {
    CheckTensor(spec, actual);
    return 0;
  }
  const auto& shape = actual.shape;
  Require(actual.dtype == "I16" && shape.size() == 3 && spec.shape.size() == 3 &&
          shape[0] == spec.shape[0] && shape[1] == spec.shape[1], spec.name);
  const int k = exl3_host::WidthCodeFromTrellisWords(shape[2]);
  Require(k >= kMinExl3K && k <= kMaxExl3K, spec.name);
  return k;
}

struct PackBytes {
  uint64_t text = 0, vision = 0, draft = 0;
};

inline PackBytes ValidateWeights(st::Checkpoint& ck, const Hy4FlashConfig& cfg, st::Checkpoint* external = nullptr) {
  Require(cfg.exl3, "EXL3 backbone");
  const st::NoMappedReads backbone_guard(ck);
  ck.Prefetch(ck.NamesEndingWith(".mul1"));
  PackBytes bytes;
  size_t count = 0;
  auto check = [&](st::Checkpoint& file, const TensorSpec& spec, uint64_t& total) {
    const auto& info = file.Info(spec.name);
    CheckPackTensor(spec, info);
    if (spec.name.ends_with(".mul1")) {
      uint32_t marker;
      file.ReadBytes(spec.name, &marker, sizeof(marker));
      Require(marker == kMul1, spec.name);
    }
    total += info.end - info.begin;
    ++count;
  };
  WeightSchema([&](const TensorSpec& s) { check(ck, s, s.name.starts_with("vit.") ? bytes.vision : bytes.text); })
      .Backbone();
  auto& draft = external ? *external : ck;
  const auto is_draft = [](const auto& kv) { return kv.first.starts_with("model.dfly_layers."); };
  const auto& index = ck.IndexMap();
  const auto embedded = std::count_if(index.begin(), index.end(), is_draft);
  Require(index.size() == count + embedded, "backbone index");
  if (external || embedded) {
    count = 0;
    const bool dense = draft.Has("model.dfly_layers.mtp_fusion.eh_proj.weight");
    if (external && !dense) draft.Prefetch(draft.NamesEndingWith(".mul1"));
    const std::optional<st::NoMappedReads> draft_guard =
        external ? std::optional<st::NoMappedReads>(std::in_place, draft) : std::nullopt;
    WeightSchema([&](const TensorSpec& s) { check(draft, s, bytes.draft); }, dense).Draft();
    Require(count == (external ? draft.IndexMap().size() : size_t(embedded)), "draft index");
  }
  return bytes;
}

}  // namespace crucible::hy4flash
