// Fail-closed 54-tensor checkpoint validator and host FP32 loader for Inkling 2 Mini DSpark MTP (mtp.safetensors).
// Supports dense BF16/F16/F32 and EXL3 mul1 linear projections.
#pragma once

#include "mtp_geometry.h"
#include "pack_reader.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::inkling2 {

struct MtpPackSummary {
  PackFormat format = PackFormat::kDenseBf16;
  int tensor_count = 0;  // logical parameter count (54 for 3-layer Inkling 2 Mini DSpark MTP)
  std::vector<Exl3LinearMeta> linears;
};

struct Inkling2MtpLayerWeights {
  std::vector<float> input_layernorm;           // [D]
  std::vector<float> dflare_norm;               // [D]
  std::vector<float> post_attention_layernorm;  // [D]
  std::vector<float> q_norm;                    // [head_dim]
  std::vector<float> k_norm;                    // [head_dim]
  std::vector<float> k_norm_ctx;                // [head_dim]

  std::vector<float> q_proj;      // [q_dim, D]
  std::vector<float> k_proj;      // [kv_dim, D]
  std::vector<float> v_proj;      // [kv_dim, D]
  std::vector<float> o_proj;      // [D, q_dim]
  std::vector<float> k_proj_ctx;  // [kv_dim, D]
  std::vector<float> v_proj_ctx;  // [kv_dim, D]

  std::vector<float> gate_proj;  // [intermediate, D]
  std::vector<float> up_proj;    // [intermediate, D]
  std::vector<float> down_proj;  // [D, intermediate]
};

struct Inkling2MtpWeights {
  Inkling2MtpGeometry geom;
  std::vector<float> fuse_weight;         // [layers + 1, num_taps]
  std::vector<float> mask_embed;          // [D]
  std::vector<float> final_norm;          // [D]
  std::vector<float> markov_dflare_norm;  // [D]
  std::vector<float> markov_w1;           // [vocab, markov_rank]
  std::vector<float> rnn_proj_w;          // [3*markov_rank, 2*markov_rank + 2*D]
  std::vector<float> rnn_proj_b;          // [3*markov_rank]
  std::vector<float> hidden_out_w;        // [D, markov_rank]
  std::vector<float> hidden_out_b;        // [D]
  std::vector<Inkling2MtpLayerWeights> layers;
};

// Validates all 54 logical DSpark MTP tensors in `ck` against `g`. Fails closed via std::runtime_error.
inline MtpPackSummary ValidateMtpPack(st::Checkpoint& ck, const Inkling2MtpGeometry& g) {
  if (!g.IsValid()) throw std::runtime_error("inkling2 mtp pack: invalid geometry");
  st::NoMappedReads no_mapped_reads(ck);

  MtpPackSummary out;
  if (ck.Has("layers.0.self_attn.q_proj.trellis")) {
    out.format = PackFormat::kExl3Mul1;
    ck.Prefetch(ck.NamesEndingWith(".mul1"));
  } else {
    out.format = PackFormat::kDenseBf16;
  }

  detail::RequireFloatShape(ck, "fuse_weight", {g.layers + 1, g.num_taps});
  detail::RequireFloatShape(ck, "mask_embed", {g.hidden});
  detail::RequireFloatShape(ck, "norm.weight", {g.hidden});
  out.tensor_count += 3;

  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  auto check_linear = [&](const std::string& prefix, int in_dim, int out_dim) {
    if (out.format == PackFormat::kExl3Mul1) {
      out.linears.push_back(detail::ValidateExl3Linear(ck, prefix, in_dim, out_dim));
    } else {
      detail::RequireFloatShape(ck, prefix + ".weight", {out_dim, in_dim});
    }
    ++out.tensor_count;
  };

  for (int l = 0; l < g.layers; ++l) {
    const std::string lp = "layers." + std::to_string(l) + ".";
    detail::RequireFloatShape(ck, lp + "input_layernorm.weight", {g.hidden});
    detail::RequireFloatShape(ck, lp + "dflare_norm.weight", {g.hidden});
    detail::RequireFloatShape(ck, lp + "post_attention_layernorm.weight", {g.hidden});
    detail::RequireFloatShape(ck, lp + "self_attn.q_norm.weight", {g.head_dim});
    detail::RequireFloatShape(ck, lp + "self_attn.k_norm.weight", {g.head_dim});
    detail::RequireFloatShape(ck, lp + "self_attn.k_norm_ctx.weight", {g.head_dim});
    out.tensor_count += 6;

    check_linear(lp + "self_attn.q_proj", g.hidden, q_dim);
    check_linear(lp + "self_attn.k_proj", g.hidden, kv_dim);
    check_linear(lp + "self_attn.v_proj", g.hidden, kv_dim);
    check_linear(lp + "self_attn.o_proj", q_dim, g.hidden);
    check_linear(lp + "self_attn.k_proj_ctx", g.hidden, kv_dim);
    check_linear(lp + "self_attn.v_proj_ctx", g.hidden, kv_dim);
    check_linear(lp + "mlp.gate_proj", g.hidden, g.intermediate);
    check_linear(lp + "mlp.up_proj", g.hidden, g.intermediate);
    check_linear(lp + "mlp.down_proj", g.intermediate, g.hidden);
  }

  detail::RequireFloatShape(ck, "markov_head.dflare_norm.weight", {g.hidden});
  detail::RequireFloatShape(ck, "markov_head.markov_w1.weight", {g.vocab, g.markov_rank});
  detail::RequireFloatShape(ck, "markov_head.rnn_proj.weight", {g.RnnProjOutDim(), g.RnnProjInDim()});
  detail::RequireFloatShape(ck, "markov_head.rnn_proj.bias", {g.RnnProjOutDim()});
  detail::RequireFloatShape(ck, "markov_head.hidden_out.weight", {g.hidden, g.markov_rank});
  detail::RequireFloatShape(ck, "markov_head.hidden_out.bias", {g.hidden});
  out.tensor_count += 6;

  return out;
}

inline Inkling2MtpWeights LoadMtpFloatWeights(st::Checkpoint& ck, const Inkling2MtpGeometry& g,
                                             const MtpPackSummary& sum) {
  Inkling2MtpWeights w;
  w.geom = g;
  const size_t d = size_t(g.hidden);
  const size_t q_dim = size_t(g.q_heads * g.head_dim);
  const size_t kv_dim = size_t(g.kv_heads * g.head_dim);
  const size_t inter = size_t(g.intermediate);
  const size_t r = size_t(g.markov_rank);

  w.fuse_weight = LoadTensorF32(ck, "fuse_weight", size_t(g.layers + 1) * size_t(g.num_taps));
  w.mask_embed = LoadTensorF32(ck, "mask_embed", d);
  w.final_norm = LoadTensorF32(ck, "norm.weight", d);

  w.layers.resize(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    Inkling2MtpLayerWeights& lw = w.layers[size_t(l)];
    const std::string lp = "layers." + std::to_string(l) + ".";
    lw.input_layernorm = LoadTensorF32(ck, lp + "input_layernorm.weight", d);
    lw.dflare_norm = LoadTensorF32(ck, lp + "dflare_norm.weight", d);
    lw.post_attention_layernorm = LoadTensorF32(ck, lp + "post_attention_layernorm.weight", d);
    lw.q_norm = LoadTensorF32(ck, lp + "self_attn.q_norm.weight", size_t(g.head_dim));
    lw.k_norm = LoadTensorF32(ck, lp + "self_attn.k_norm.weight", size_t(g.head_dim));
    lw.k_norm_ctx = LoadTensorF32(ck, lp + "self_attn.k_norm_ctx.weight", size_t(g.head_dim));

    if (sum.format == PackFormat::kExl3Mul1) continue;
    lw.q_proj = LoadTensorF32(ck, lp + "self_attn.q_proj.weight", q_dim * d);
    lw.k_proj = LoadTensorF32(ck, lp + "self_attn.k_proj.weight", kv_dim * d);
    lw.v_proj = LoadTensorF32(ck, lp + "self_attn.v_proj.weight", kv_dim * d);
    lw.o_proj = LoadTensorF32(ck, lp + "self_attn.o_proj.weight", d * q_dim);
    lw.k_proj_ctx = LoadTensorF32(ck, lp + "self_attn.k_proj_ctx.weight", kv_dim * d);
    lw.v_proj_ctx = LoadTensorF32(ck, lp + "self_attn.v_proj_ctx.weight", kv_dim * d);
    lw.gate_proj = LoadTensorF32(ck, lp + "mlp.gate_proj.weight", inter * d);
    lw.up_proj = LoadTensorF32(ck, lp + "mlp.up_proj.weight", inter * d);
    lw.down_proj = LoadTensorF32(ck, lp + "mlp.down_proj.weight", d * inter);
  }

  w.markov_dflare_norm = LoadTensorF32(ck, "markov_head.dflare_norm.weight", d);
  w.markov_w1 = LoadTensorF32(ck, "markov_head.markov_w1.weight", size_t(g.vocab) * r);
  w.rnn_proj_w = LoadTensorF32(ck, "markov_head.rnn_proj.weight", size_t(g.RnnProjOutDim()) * size_t(g.RnnProjInDim()));
  w.rnn_proj_b = LoadTensorF32(ck, "markov_head.rnn_proj.bias", size_t(g.RnnProjOutDim()));
  w.hidden_out_w = LoadTensorF32(ck, "markov_head.hidden_out.weight", d * r);
  w.hidden_out_b = LoadTensorF32(ck, "markov_head.hidden_out.bias", d);
  return w;
}

inline Inkling2MtpWeights LoadDenseMtpWeights(st::Checkpoint& ck, const Inkling2MtpGeometry& g) {
  const auto sum = ValidateMtpPack(ck, g);
  if (sum.format != PackFormat::kDenseBf16) {
    throw std::runtime_error("inkling2 mtp: LoadDenseMtpWeights requires dense float weights");
  }
  return LoadMtpFloatWeights(ck, g, sum);
}

}  // namespace crucible::inkling2
