// Upload from a validated safetensors pack without expanding quantized matrices.
#pragma once

#include "gpu_arena.h"
#include "gpu_mtp_state.h"

#include <unordered_map>

namespace crucible::inkling2 {
namespace upload {

inline size_t PayloadBytes(st::Checkpoint& ck, const std::string& key) {
  const auto& t = ck.Info(key);
  return t.end - t.begin;
}

inline const uint8_t* CopyTensor(DeviceArena& arena, st::Checkpoint& ck, const std::string& key) {
  size_t bytes = 0;
  const auto* src = ck.Data(key, &bytes);
  return arena.UploadRaw(src, bytes);
}

inline DeviceBlockFp BlockMatrix(DeviceArena& arena, st::Checkpoint& ck, const std::string& name, int experts) {
  DeviceBlockFp ref;
  if (ck.Info(name).dtype == "U8") {
    const float denom = LoadTensorF32(ck, name + "_outer_scale_denominator", 1).front();
    auto outer = LoadTensorF32(ck, name + "_amax", experts);
    for (float& a : outer) a = Nvfp4OuterScale(a, denom);
    ref.outer = arena.UploadVector(outer);
  }
  ref.values = CopyTensor(arena, ck, name);
  ref.scales = CopyTensor(arena, ck, name + "_scale");
  return ref;
}

inline void UploadBlockLayers(Inkling2DeviceWeights& dw, st::Checkpoint& ck) {
  for (int l = 0; l < dw.geom.layers; ++l) {
    const auto prefix = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
    auto& arena = dw.arena0_moe_layers[l];
    auto& layer = dw.layers[l];
    layer.block_gu = BlockMatrix(arena, ck, prefix + "w13_weight", dw.geom.n_experts);
    layer.block_down = BlockMatrix(arena, ck, prefix + "w2_weight", dw.geom.n_experts);
  }
}

// Every matrix can have a different width. Use the same traversal to size and
// populate each arena, including a dense head on an otherwise EXL3 pack.
using LinearIndex = std::unordered_map<std::string, const Exl3LinearMeta*>;

inline Inkling2LinearRef Matrix(const LinearIndex& index, const std::string& prefix, st::Checkpoint& ck,
                                size_t& bytes, DeviceArena* arena) {
  const auto& m = *index.at(prefix);
  bytes = CheckedAddBytes(bytes, Exl3MatrixBytes(m.in_dim, m.out_dim, m.k));
  if (!arena) return {};
  return UploadExl3LinearToArena(*arena, ck.Data(prefix + ".trellis"),
                                 reinterpret_cast<const uint16_t*>(ck.Data(prefix + ".suh")),
                                 reinterpret_cast<const uint16_t*>(ck.Data(prefix + ".svh")),
                                 m.in_dim, m.out_dim, m.k);
}

inline void Exl3Layers(const Inkling2Geometry& g, const PackSummary& pack, const LinearIndex& index, st::Checkpoint& ck,
                       Inkling2ArenaPlan& plan, Inkling2DeviceWeights* dw) {
  size_t attn = 0;
  auto projection = [&](const std::string& key) {
    return Matrix(index, key, ck, attn, dw ? &dw->arena1_attn_head : nullptr);
  };
  for (int l = 0; l < g.layers; ++l) {
    const auto layer = "model.llm.layers." + std::to_string(l) + ".";
    DeviceLayerWeights scratch;
    auto& dst = dw ? dw->layers[l] : scratch;
    dst.wq = projection(layer + "attn.wq_du");
    dst.wk = projection(layer + "attn.wk_dv");
    dst.wv = projection(layer + "attn.wv_dv");
    dst.wo = projection(layer + "attn.wo_ud");
    dst.gate_attn = projection(layer + "attn.gate_attn");
    dst.wr = projection(layer + "attn.wr_du");
    if (pack.BlockFpExperts()) continue;
    auto* arena = dw ? &dw->arena0_moe_layers[l] : nullptr;
    size_t bytes = Align256(CheckedMulBytes(g.n_experts, sizeof(DeviceExl3Expert)));
    std::vector<DeviceExl3Expert> experts(g.n_experts);
    for (int e = 0; e < g.n_experts; ++e) {
      const auto prefix = layer + "mlp.experts." + std::to_string(e) + ".";
      experts[e].gate = Matrix(index, prefix + "gate_proj", ck, bytes, arena);
      experts[e].up = Matrix(index, prefix + "up_proj", ck, bytes, arena);
      experts[e].down = Matrix(index, prefix + "down_proj", ck, bytes, arena);
    }
    if (arena) {
      int min_k = crucible::kMaxWideDecodeK;
      int max_k = 0;
      for (const auto& ex : experts) {
        min_k = std::min({min_k, ex.gate.k, ex.up.k, ex.down.k});
        max_k = std::max({max_k, ex.gate.k, ex.up.k, ex.down.k});
      }
      dst.exl3_moe_min_k = experts.empty() ? 0 : min_k;
      dst.exl3_moe_max_k = max_k;
      dst.exl3_experts = arena->UploadVector(experts);
    }
    plan.arena0_moe_layers[l] = bytes;
  }
  if (index.contains("model.llm.unembed")) {
    const auto head = projection("model.llm.unembed");
    if (dw) dw->unembed = head;
  } else {
    attn = CheckedAddBytes(attn, Align256(CheckedMul3(g.hidden, g.unpadded_vocab, sizeof(float))));
  }
  plan.arena1_attn_head = attn;
}

inline Inkling2ArenaPlan Plan(st::Checkpoint& ck, const Inkling2Geometry& g, const PackSummary& pack,
                              const LinearIndex& index) {
  auto plan = PlanInkling2DenseArenas(g, [&](int l, const char* key) {
    if (pack.Exl3Attention()) return PrepType::kF32;  // Exl3Layers replaces this arena plan.
    return PrepDtype(ck.Info("model.llm.layers." + std::to_string(l) + ".attn." + key + ".weight").dtype);
  });
  plan.arena2_small_embed = PlanSmallEmbedArenaBytes(g, pack.embed_k, [&](int l, const std::string& key) {
    return PrepDtype(ck.Info("model.llm.layers." + std::to_string(l) + "." + key).dtype);
  });
  if (pack.Exl3Attention()) {
    if (pack.unembed_k && size_t(pack.unembed_out_dim) > CheckedAlignUp(g.vocab, 128)) {
      throw std::invalid_argument("inkling2: padded EXL3 head exceeds workspace");
    }
    Exl3Layers(g, pack, index, ck, plan, nullptr);
  }
  if (pack.BlockFpExperts()) {
    for (int l = 0; l < g.layers; ++l) {
      size_t bytes = 0;
      for (const char* name : {"w13_weight", "w2_weight"}) {
        const auto key = "model.llm.layers." + std::to_string(l) + ".mlp.experts." + name;
        bytes = CheckedAddBytes(bytes, Align256(PayloadBytes(ck, key)));
        bytes = CheckedAddBytes(bytes, Align256(PayloadBytes(ck, key + "_scale")));
        if (ck.Info(key).dtype == "U8") {
          bytes = CheckedAddBytes(bytes, Align256(CheckedMulBytes(g.n_experts, sizeof(float))));
        }
      }
      plan.arena0_moe_layers[l] = bytes;
    }
  }
  if (pack.bf16_head) {
    const size_t n = CheckedMulBytes(g.unpadded_vocab, g.hidden);
    plan.arena1_attn_head -= Align256(CheckedMulBytes(n, sizeof(float)));
    plan.arena1_attn_head = CheckedAddBytes(plan.arena1_attn_head, Align256(CheckedMulBytes(n, sizeof(uint16_t))));
  }
  return plan;
}
}  // namespace upload

inline Inkling2DeviceWeights UploadInkling2Checkpoint(st::Checkpoint& ck, const Inkling2Geometry& g) {
  const PackSummary pack = ValidatePack(ck, g);
  upload::LinearIndex index;
  for (const auto& matrix : pack.linears) index.emplace(matrix.prefix, &matrix);
  auto plan = upload::Plan(ck, g, pack, index);
  auto dw = UploadFloatWeights(LoadFloatWeights(ck, g, pack), pack, plan, &ck);
  if (pack.bf16_head) {
    // Exclude padding before upload. Both the target and drafter reuse this matrix.
    const size_t bytes = CheckedMul3(g.unpadded_vocab, g.hidden, sizeof(uint16_t));
    dw.unembed.in_dim = g.hidden;
    dw.unembed.out_dim = g.unpadded_vocab;
    dw.unembed.bf16_w = reinterpret_cast<const uint16_t*>(
        dw.arena1_attn_head.UploadRaw(ck.Data("model.llm.unembed.weight"), bytes));
  }
  if (pack.quantized_embed) {
    dw.quant_embed = true;
    dw.embed_k = pack.embed_k;
    dw.embed_groups = crucible::EmbedTrellisGroups(g.hidden);
    dw.embed_trellis = reinterpret_cast<const uint16_t*>(
        upload::CopyTensor(dw.arena2_small_embed, ck, "model.llm.embed.trellis"));
    dw.embed_signs = dw.arena2_small_embed.UploadVector(
        LoadTensorF32(ck, "model.llm.embed.signs", size_t(dw.embed_groups) * crucible::kEmbedGroupDim));
  }
  if (pack.BlockFpExperts()) upload::UploadBlockLayers(dw, ck);
  if (pack.Exl3Attention()) upload::Exl3Layers(g, pack, index, ck, plan, &dw);
  return dw;
}

inline Inkling2MtpDeviceWeights UploadInkling2MtpCheckpoint(
    st::Checkpoint& ck, const Inkling2MtpGeometry& g, const MtpPackSummary& pack) {
  upload::LinearIndex index;
  size_t bytes = 0;
  for (const auto& m : pack.linears) {
    index.emplace(m.prefix, &m);
    bytes = CheckedAddBytes(bytes, Exl3MatrixBytes(m.in_dim, m.out_dim, m.k));
  }
  auto dw = UploadMtpFloatWeights(LoadMtpFloatWeights(ck, g, pack), bytes, &ck);
  if (pack.format == PackFormat::kDenseBf16) return dw;
  size_t used = 0;
  for (int l = 0; l < g.layers; ++l) {
    auto& layer = dw.layers[l];
    auto matrix = [&](const char* name) {
      const auto prefix = "layers." + std::to_string(l) + "." + name;
      return upload::Matrix(index, prefix, ck, used, &dw.arena);
    };
    layer.q_proj = matrix("self_attn.q_proj");
    layer.k_proj = matrix("self_attn.k_proj");
    layer.v_proj = matrix("self_attn.v_proj");
    layer.o_proj = matrix("self_attn.o_proj");
    layer.k_proj_ctx = matrix("self_attn.k_proj_ctx");
    layer.v_proj_ctx = matrix("self_attn.v_proj_ctx");
    layer.gate_proj = matrix("mlp.gate_proj");
    layer.up_proj = matrix("mlp.up_proj");
    layer.down_proj = matrix("mlp.down_proj");
  }
  if (used != bytes) throw std::logic_error("inkling2: inconsistent MTP matrix plan");
  return dw;
}

}  // namespace crucible::inkling2
