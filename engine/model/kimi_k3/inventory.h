// The tensor names, shapes and storage that a Kimi K3 or K3.1 pack must have, and a check of shard headers against them.
// The names follow the Apache-2.0 loaders that docs/THIRD_PARTY.md credits.
#pragma once

#include "checked_bytes.h"
#include "config.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace crucible::kimi_k3 {

enum class TensorRole { kDense, kMxfp4Codes, kMxfp4Scales };

struct TensorSpec {
  std::string name;
  TensorRole role = TensorRole::kDense;
  std::vector<int64_t> shape;
  std::vector<std::vector<int64_t>> other_shapes;  // equal content with another axis or a padded tail
};

inline constexpr int kMxfp4Group = 32;  // input values that share one exponent byte

namespace detail {

using Emit = std::function<void(TensorSpec)>;

inline void EmitGlu(const Emit& emit, const std::string& at, int64_t in, int64_t mid) {
  emit({at + "gate_proj.weight", TensorRole::kDense, {mid, in}, {}});
  emit({at + "up_proj.weight", TensorRole::kDense, {mid, in}, {}});
  emit({at + "down_proj.weight", TensorRole::kDense, {in, mid}, {}});
}

inline void EmitKda(const Emit& emit, const std::string& at, const KimiK3Geometry& g) {
  const int64_t width = g.KdaWidth(), heads = g.kda_heads, d = g.kda_head_dim, taps = g.kda_conv_taps;
  for (const char* name : {"q", "k", "v", "g"})
    emit({at + name + "_proj.weight", TensorRole::kDense, {width, g.hidden}, {}});
  emit({at + "b_proj.weight", TensorRole::kDense, {heads, g.hidden}, {}});
  emit({at + "f_a_proj.weight", TensorRole::kDense, {d, g.hidden}, {}});
  emit({at + "f_b_proj.weight", TensorRole::kDense, {width, d}, {}});
  emit({at + "o_proj.weight", TensorRole::kDense, {g.hidden, width}, {}});
  for (const char* name : {"q", "k", "v"}) {
    emit({at + name + "_conv1d.weight", TensorRole::kDense, {width, taps}, {{width, 1, taps}}});
  }
  // One value for each head. Some packs pad the row to the head dimension or keep the broadcast axes.
  TensorSpec a_log{at + "A_log", TensorRole::kDense, {heads}, {{1, 1, heads, 1}}};
  if (d > heads) a_log.other_shapes.push_back({d});
  emit(std::move(a_log));
  emit({at + "dt_bias", TensorRole::kDense, {width}, {}});
  emit({at + "o_norm.weight", TensorRole::kDense, {d}, {}});
}

inline void EmitMla(const Emit& emit, const std::string& at, const KimiK3Geometry& g) {
  const int64_t heads = g.mla_heads, out = heads * g.v_dim;
  emit({at + "q_a_proj.weight", TensorRole::kDense, {g.q_rank, g.hidden}, {}});
  emit({at + "q_a_layernorm.weight", TensorRole::kDense, {g.q_rank}, {}});
  emit({at + "q_b_proj.weight", TensorRole::kDense, {heads * g.QkDim(), g.q_rank}, {}});
  emit({at + "kv_a_proj_with_mqa.weight", TensorRole::kDense, {int64_t(g.kv_rank) + g.qk_extra_dim, g.hidden}, {}});
  emit({at + "kv_a_layernorm.weight", TensorRole::kDense, {g.kv_rank}, {}});
  emit({at + "kv_b_proj.weight", TensorRole::kDense, {heads * (int64_t(g.qk_nope_dim) + g.v_dim), g.kv_rank}, {}});
  emit({at + "g_proj.weight", TensorRole::kDense, {out, g.hidden}, {}});
  emit({at + "o_proj.weight", TensorRole::kDense, {g.hidden, out}, {}});
  if (!g.HasDsa()) return;
  const int64_t index_heads = g.index_heads, d = g.index_head_dim;
  emit({at + "indexer.wq_b.weight", TensorRole::kDense, {index_heads * d, g.q_rank}, {}});
  emit({at + "indexer.wk.weight", TensorRole::kDense, {d, g.hidden}, {}});
  emit({at + "indexer.weights_proj.weight", TensorRole::kDense, {index_heads, g.hidden}, {}});
  emit({at + "indexer.k_norm.weight", TensorRole::kDense, {d}, {}});
  emit({at + "indexer.k_norm.bias", TensorRole::kDense, {d}, {}});
}

inline void EmitMoe(const Emit& emit, const std::string& at, const KimiK3Geometry& g) {
  const int64_t latent = g.latent_dim, mid = g.moe_intermediate;
  emit({at + "gate.weight", TensorRole::kDense, {g.experts, g.hidden}, {}});
  emit({at + "gate.e_score_correction_bias", TensorRole::kDense, {g.experts}, {}});
  EmitGlu(emit, at + "shared_experts.", g.hidden, mid * g.shared_experts);
  emit({at + "routed_expert_down_proj.weight", TensorRole::kDense, {latent, g.hidden}, {}});
  emit({at + "routed_expert_norm.weight", TensorRole::kDense, {latent}, {}});
  emit({at + "routed_expert_up_proj.weight", TensorRole::kDense, {g.hidden, latent}, {}});
  for (int e = 0; e < g.experts; ++e) {
    const std::string expert = at + "experts." + std::to_string(e) + ".w";
    // w1 is the gate, w2 the way back to the latent space and w3 the linear branch.
    for (int part = 1; part <= 3; ++part) {
      const int64_t rows = part == 2 ? latent : mid, cols = part == 2 ? mid : latent;
      const std::string name = expert + std::to_string(part);
      emit({name + ".weight_packed", TensorRole::kMxfp4Codes, {rows, cols / 2}, {}});
      emit({name + ".weight_scale", TensorRole::kMxfp4Scales, {rows, cols / kMxfp4Group}, {}});
    }
  }
}

inline uint64_t DtypeBytes(const std::string& dtype) {
  if (dtype == "U8" || dtype == "I8" || dtype == "BOOL") return 1;
  if (dtype == "BF16" || dtype == "F16" || dtype == "I16" || dtype == "U16") return 2;
  if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
  if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
  return 0;
}

inline bool DtypeFits(TensorRole role, const std::string& dtype) {
  if (role == TensorRole::kDense) return dtype == "BF16" || dtype == "F16" || dtype == "F32";
  return dtype == "U8";
}

}  // namespace detail

// Calls emit(TensorSpec) for each text tensor of the pack. K3 has about 500,000 of them, so no list is built.
template <class EmitSpec>
void ForEachTensorSpec(const KimiK3Descriptor& d, EmitSpec&& emit_spec) {
  const KimiK3Geometry& g = d.geometry;
  RequireDescriptor(d);
  if (!d.mxfp4_experts) throw std::invalid_argument("kimi_k3 inventory: the routed experts must be MXFP4");
  if (g.latent_dim % kMxfp4Group != 0 || g.moe_intermediate % kMxfp4Group != 0) {
    throw std::invalid_argument("kimi_k3 inventory: MXFP4 needs expert widths that are multiples of 32");
  }
  const detail::Emit emit = std::ref(emit_spec);
  const std::string model = "language_model.model.";
  const int64_t hidden = g.hidden;
  emit({model + "embed_tokens.weight", TensorRole::kDense, {g.vocab, hidden}, {}});
  for (int l = 0; l < g.layers; ++l) {
    const std::string layer = model + "layers." + std::to_string(l) + ".";
    for (const char* name :
         {"input_layernorm", "post_attention_layernorm", "self_attention_res_norm", "mlp_res_norm"}) {
      emit({layer + name + ".weight", TensorRole::kDense, {hidden}, {}});
    }
    for (const char* name : {"self_attention_res_proj", "mlp_res_proj"}) {
      emit({layer + name + ".weight", TensorRole::kDense, {1, hidden}, {}});
    }
    if (d.schedule.attention[size_t(l)] == AttentionKind::kKda) {
      detail::EmitKda(emit, layer + "self_attn.", g);
    } else {
      detail::EmitMla(emit, layer + "self_attn.", g);
    }
    if (d.schedule.mlp[size_t(l)] == MlpKind::kDense) {
      detail::EmitGlu(emit, layer + "mlp.", hidden, g.dense_intermediate);
    } else {
      detail::EmitMoe(emit, layer + "block_sparse_moe.", g);
    }
  }
  emit({model + "output_attn_res_norm.weight", TensorRole::kDense, {hidden}, {}});
  emit({model + "output_attn_res_proj.weight", TensorRole::kDense, {1, hidden}, {}});
  emit({model + "norm.weight", TensorRole::kDense, {hidden}, {}});
  emit({"language_model.lm_head.weight", TensorRole::kDense, {g.vocab, hidden}, {}});
}

// One entry of a safetensors shard header.
struct TensorHeader {
  std::string name, dtype, shard;
  std::vector<int64_t> shape;
  uint64_t begin = 0, end = 0;  // byte range inside the shard
};

struct InventorySummary {
  uint64_t tensors = 0, payload_bytes = 0;
  uint64_t mxfp4_weights = 0;                   // logical weights, two in each code byte
  uint64_t dense_elements = 0;                  // text tensors that are not MXFP4
  uint64_t media_tensors = 0, media_bytes = 0;  // present, and not checked against a shape
  uint64_t largest_tensor_bytes = 0, largest_shard_bytes = 0;
};

namespace detail {

[[noreturn]] inline void RefuseTensor(const std::string& name, const std::string& why) {
  throw std::invalid_argument("kimi_k3 inventory: " + name + " " + why);
}

inline uint64_t CheckedElements(const TensorHeader& h) {
  uint64_t elements = 1;
  for (const int64_t n : h.shape) {
    if (n < 1) RefuseTensor(h.name, "has a shape with a dimension below 1");
    elements = CheckedProduct({elements, uint64_t(n)});
  }
  return elements;
}

inline uint64_t CheckedPayload(const TensorHeader& h) {
  const uint64_t width = DtypeBytes(h.dtype);
  if (width == 0) RefuseTensor(h.name, "has the unknown dtype " + h.dtype);
  const uint64_t bytes = CheckedProduct({CheckedElements(h), width});
  if (h.end < h.begin || h.end - h.begin != bytes)
    RefuseTensor(h.name, "has a byte range that does not match its shape");
  return bytes;
}

inline void CheckSpec(const TensorSpec& spec, const TensorHeader& h) {
  if (!DtypeFits(spec.role, h.dtype)) RefuseTensor(h.name, "has the unsupported dtype " + h.dtype);
  const auto& others = spec.other_shapes;
  if (h.shape != spec.shape && std::find(others.begin(), others.end(), h.shape) == others.end()) {
    RefuseTensor(h.name, "has a shape that does not match the configuration");
  }
}

// The ranges of a shard start at zero and leave no hole, as the safetensors format requires. So the sum of the payloads
// is also the size that the data part of the file must have.
inline void RequirePackedShards(std::span<const TensorHeader> headers) {
  std::vector<const TensorHeader*> order;
  for (const TensorHeader& h : headers) order.push_back(&h);
  std::sort(order.begin(), order.end(), [](const TensorHeader* a, const TensorHeader* b) {
    return a->shard != b->shard ? a->shard < b->shard : a->begin < b->begin;
  });
  for (size_t i = 0; i < order.size(); ++i) {
    const bool first = i == 0 || order[i]->shard != order[i - 1]->shard;
    const uint64_t want = first ? 0 : order[i - 1]->end;
    if (order[i]->begin < want) RefuseTensor(order[i]->name, "overlaps " + order[i - 1]->name);
    if (order[i]->begin > want) RefuseTensor(order[i]->name, "comes after a gap in shard " + order[i]->shard);
  }
}

// Some packs leave out the inner "model." of a layer name. The pinned loaders read both forms.
inline std::string CanonicalName(const std::string& name) {
  const std::string shorter = "language_model.layers.";
  return name.starts_with(shorter) ? "language_model.model.layers." + name.substr(shorter.size()) : name;
}

}  // namespace detail

// Checks that the headers hold each text tensor once with the right shape, storage and byte range, and nothing unknown.
// Vision and projector tensors are only counted: a caller must refuse media until that path has its own parity test.
inline InventorySummary ValidateInventory(const KimiK3Descriptor& d, std::span<const TensorHeader> headers) {
  std::unordered_map<std::string, size_t> by_name;
  InventorySummary sum;
  std::unordered_map<std::string_view, uint64_t> shard_bytes;
  for (size_t i = 0; i < headers.size(); ++i) {
    const TensorHeader& h = headers[i];
    if (!by_name.emplace(detail::CanonicalName(h.name), i).second) detail::RefuseTensor(h.name, "is listed twice");
    const uint64_t bytes = detail::CheckedPayload(h);
    sum.payload_bytes = CheckedSum({sum.payload_bytes, bytes});
    sum.largest_tensor_bytes = std::max(sum.largest_tensor_bytes, bytes);
    uint64_t& shard = shard_bytes[h.shard];
    sum.largest_shard_bytes = std::max(sum.largest_shard_bytes, shard += bytes);
  }
  sum.tensors = headers.size();
  detail::RequirePackedShards(headers);

  std::vector<char> known(headers.size(), 0);
  std::string missing;
  ForEachTensorSpec(d, [&](const TensorSpec& spec) {
    const auto at = by_name.find(spec.name);
    if (at == by_name.end()) {
      if (missing.empty()) missing = spec.name;
      return;
    }
    const TensorHeader& h = headers[at->second];
    detail::CheckSpec(spec, h);
    known[at->second] = 1;
    const uint64_t elements = detail::CheckedElements(h);
    // The logical count is twice the bytes, so the checked payload sum does not bound it.
    if (spec.role == TensorRole::kMxfp4Codes)
      sum.mxfp4_weights = CheckedSum({sum.mxfp4_weights, CheckedProduct({2, elements})});
    if (spec.role == TensorRole::kDense) sum.dense_elements = CheckedSum({sum.dense_elements, elements});
  });
  for (size_t i = 0; i < headers.size(); ++i) {
    if (known[i]) continue;
    const TensorHeader& h = headers[i];
    if (!h.name.starts_with("vision_tower.") && !h.name.starts_with("mm_projector.")) {
      detail::RefuseTensor(h.name, "is not in the inventory");
    }
    ++sum.media_tensors;
    sum.media_bytes += h.end - h.begin;
  }
  if (!missing.empty()) detail::RefuseTensor(missing, "has no header");
  return sum;
}

}  // namespace crucible::kimi_k3
