// A whole Kimi K3 text model on the CPU for small synthetic weights: the weight container with its shape check, the state of
// one sequence, and a forward pass that prefills and decodes.
#pragma once

#include "geometry.h"
#include "ref_attention.h"
#include "ref_attn_res.h"
#include "ref_kda.h"
#include "ref_moe.h"

#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::kimi_k3 {

struct LayerWeights {
  std::vector<float> input_norm, post_attention_norm;  // [hidden]
  ResidualRead attention_read, mlp_read;
  // The schedule says which of these a layer uses.
  KdaWeights kda;
  MlaWeights mla;
  IndexerWeights indexer;
  GluMlp dense;
  LatentMoeWeights moe;
};

struct KimiK3RefWeights {
  KimiK3Geometry geometry;
  KimiK3Schedule schedule;
  std::vector<float> embed;  // [vocab, hidden]
  std::vector<LayerWeights> layers;
  ResidualRead output_read;
  std::vector<float> final_norm;  // [hidden]
  std::vector<float> lm_head;     // [vocab, hidden]
};

namespace detail {

inline void RequireShape(const std::vector<float>& values, const std::string& name, size_t rows, size_t cols = 1) {
  if (values.size() == rows * cols) return;
  throw std::invalid_argument("kimi_k3 reference: " + name + " has " + std::to_string(values.size()) +
                              " values, expected " + std::to_string(rows) + " x " + std::to_string(cols));
}

inline void RequireGlu(const GluMlp& m, const std::string& name, int in, int mid) {
  if (m.in != in || m.mid != mid)
    throw std::invalid_argument("kimi_k3 reference: " + name + " has another width than the geometry");
  RequireShape(m.gate, name + ".gate", size_t(mid), size_t(in));
  RequireShape(m.up, name + ".up", size_t(mid), size_t(in));
  RequireShape(m.down, name + ".down", size_t(in), size_t(mid));
}

inline void RequireRead(const ResidualRead& read, const std::string& name, size_t hidden) {
  RequireShape(read.norm, name + ".norm", hidden);
  RequireShape(read.projection, name + ".projection", hidden);
}

inline void RequireKda(const KdaWeights& w, const std::string& at, const KimiK3Geometry& g) {
  const size_t hidden = size_t(g.hidden), width = size_t(g.KdaWidth()), heads = size_t(g.kda_heads),
               d = size_t(g.kda_head_dim);
  RequireShape(w.q, at + "q", width, hidden);
  RequireShape(w.k, at + "k", width, hidden);
  RequireShape(w.v, at + "v", width, hidden);
  RequireShape(w.g, at + "g", width, hidden);
  RequireShape(w.b, at + "b", heads, hidden);
  RequireShape(w.f_a, at + "f_a", d, hidden);
  RequireShape(w.f_b, at + "f_b", width, d);
  RequireShape(w.o, at + "o", hidden, width);
  RequireShape(w.conv, at + "conv", 3 * width, size_t(g.kda_conv_taps));
  if (!(w.a_log.size() == d && d > heads)) RequireShape(w.a_log, at + "a_log", heads);
  RequireShape(w.dt_bias, at + "dt_bias", width);
  RequireShape(w.o_norm, at + "o_norm", d);
}

inline void RequireMla(const MlaWeights& w, const std::string& at, const KimiK3Geometry& g) {
  const size_t hidden = size_t(g.hidden), heads = size_t(g.mla_heads), out = heads * size_t(g.v_dim);
  const size_t q_rank = size_t(g.q_rank), kv_rank = size_t(g.kv_rank);
  RequireShape(w.q_a, at + "q_a", q_rank, hidden);
  RequireShape(w.q_a_norm, at + "q_a_norm", q_rank);
  RequireShape(w.q_b, at + "q_b", heads * size_t(g.QkDim()), q_rank);
  RequireShape(w.kv_a, at + "kv_a", CacheRowWidth(g), hidden);
  RequireShape(w.kv_a_norm, at + "kv_a_norm", kv_rank);
  RequireShape(w.kv_b, at + "kv_b", heads * (size_t(g.qk_nope_dim) + size_t(g.v_dim)), kv_rank);
  RequireShape(w.gate, at + "gate", out, hidden);
  RequireShape(w.o, at + "o", hidden, out);
}

inline void RequireIndexer(const IndexerWeights& w, const std::string& at, const KimiK3Geometry& g) {
  const size_t hidden = size_t(g.hidden), heads = size_t(g.index_heads), d = size_t(g.index_head_dim);
  RequireShape(w.wq_b, at + "wq_b", heads * d, size_t(g.q_rank));
  RequireShape(w.wk, at + "wk", d, hidden);
  RequireShape(w.weights_proj, at + "weights_proj", heads, hidden);
  RequireShape(w.k_norm_gain, at + "k_norm_gain", d);
  RequireShape(w.k_norm_bias, at + "k_norm_bias", d);
}

inline void RequireMoe(const LatentMoeWeights& w, const std::string& at, const KimiK3Geometry& g) {
  const size_t hidden = size_t(g.hidden), experts = size_t(g.experts), latent = size_t(g.latent_dim);
  RequireShape(w.router, at + "router", experts, hidden);
  RequireShape(w.correction_bias, at + "correction_bias", experts);
  RequireShape(w.reduce, at + "reduce", latent, hidden);
  RequireShape(w.norm, at + "norm", latent);
  RequireShape(w.expand, at + "expand", hidden, latent);
  RequireGlu(w.shared, at + "shared", g.hidden, g.moe_intermediate * g.shared_experts);
  if (w.experts.size() != experts)
    throw std::invalid_argument("kimi_k3 reference: " + at + "experts has another count than the geometry");
  for (size_t e = 0; e < experts; ++e)
    RequireGlu(w.experts[e], at + "experts." + std::to_string(e), g.latent_dim, g.moe_intermediate);
}

}  // namespace detail

inline void RequireShapes(const KimiK3RefWeights& w) {
  const KimiK3Geometry& g = w.geometry;
  RequireValid(g);
  RequireMatches(g, w.schedule);
  const size_t hidden = size_t(g.hidden);
  detail::RequireShape(w.embed, "embed", size_t(g.vocab), hidden);
  if (w.layers.size() != size_t(g.layers))
    throw std::invalid_argument("kimi_k3 reference: layers has another count than the geometry");
  for (size_t l = 0; l < w.layers.size(); ++l) {
    const LayerWeights& lw = w.layers[l];
    const std::string at = "layer " + std::to_string(l) + " ";
    detail::RequireShape(lw.input_norm, at + "input_norm", hidden);
    detail::RequireShape(lw.post_attention_norm, at + "post_attention_norm", hidden);
    detail::RequireRead(lw.attention_read, at + "attention_read", hidden);
    detail::RequireRead(lw.mlp_read, at + "mlp_read", hidden);
    if (w.schedule.attention[l] == AttentionKind::kKda) {
      detail::RequireKda(lw.kda, at + "kda.", g);
    } else {
      detail::RequireMla(lw.mla, at + "mla.", g);
      if (g.HasDsa()) detail::RequireIndexer(lw.indexer, at + "indexer.", g);
    }
    if (w.schedule.mlp[l] == MlpKind::kDense) {
      detail::RequireGlu(lw.dense, at + "dense", g.hidden, g.dense_intermediate);
    } else {
      detail::RequireMoe(lw.moe, at + "moe.", g);
    }
  }
  detail::RequireRead(w.output_read, "output_read", hidden);
  detail::RequireShape(w.final_norm, "final_norm", hidden);
  detail::RequireShape(w.lm_head, "lm_head", size_t(g.vocab), hidden);
}

// One sequence. Each layer uses its KDA state or its global cache; the other one stays empty. A state has no record of the
// weights: use one state and its checkpoints with one weight set only.
struct KimiK3State {
  KimiK3Geometry geometry;
  KimiK3Schedule schedule;
  std::vector<int> tokens;
  std::vector<KdaState> kda;
  std::vector<GlobalCache> global;
  KimiK3State(const KimiK3Geometry& g, const KimiK3Schedule& s)
      : geometry(g), schedule(s), kda(size_t(g.layers)), global(size_t(g.layers)) {
    RequireValid(g);
    RequireMatches(g, s);
    for (size_t l = 0; l < kda.size(); ++l) {
      if (s.attention[l] == AttentionKind::kKda) kda[l] = KdaState(g);
    }
  }
  bool operator==(const KimiK3State&) const = default;
};

// The recurrent part of a state at a token prefix. A recurrent state cannot go back, and a cache of token rows can: a
// restore cuts the rows that the slot still has. Those rows can come from a later pass over the same tokens. When the two
// passes used different attention paths, they agree only within rounding, and so does the restored state.
struct KimiK3Checkpoint {
  KimiK3Geometry geometry;
  KimiK3Schedule schedule;
  std::vector<int> tokens;
  std::vector<KdaState> kda;
};

namespace detail {

[[noreturn]] inline void RefuseDamaged(const std::string& what) {
  throw std::invalid_argument("kimi_k3 reference: " + what + " is damaged: its rows do not match the geometry");
}

inline bool KdaStatesFit(const std::vector<KdaState>& kda, const KimiK3Geometry& g, const KimiK3Schedule& s) {
  RequireMatches(g, s);
  if (kda.size() != size_t(g.layers)) return false;
  const size_t width = size_t(g.KdaWidth()), d = size_t(g.kda_head_dim), past = size_t(g.kda_conv_taps - 1);
  for (size_t l = 0; l < kda.size(); ++l) {
    const size_t used = s.attention[l] == AttentionKind::kKda ? width : 0;
    if (kda[l].matrix.size() != used * d || kda[l].history.size() != 3 * used * past) return false;
  }
  return true;
}

inline void RequireSoundState(const KimiK3State& state) {
  const KimiK3Geometry& g = state.geometry;
  bool ok = KdaStatesFit(state.kda, g, state.schedule) && state.global.size() == size_t(g.layers);
  for (size_t l = 0; ok && l < state.global.size(); ++l) {
    const size_t tokens = state.schedule.attention[l] == AttentionKind::kKda ? 0 : state.tokens.size();
    ok = state.global[l].rows.size() == tokens * CacheRowWidth(g) &&
         state.global[l].index.size() == tokens * size_t(g.index_head_dim);
  }
  if (!ok) RefuseDamaged("the state");
}

inline void CutGlobalRows(KimiK3State& state, size_t tokens) {
  for (GlobalCache& cache : state.global) {
    cache.rows.resize(std::min(cache.rows.size(), tokens * CacheRowWidth(state.geometry)));
    cache.index.resize(std::min(cache.index.size(), tokens * size_t(state.geometry.index_head_dim)));
  }
}

}  // namespace detail

inline KimiK3Checkpoint SaveCheckpoint(const KimiK3State& state) {
  return {state.geometry, state.schedule, state.tokens, state.kda};
}

inline void RestoreCheckpoint(const KimiK3Checkpoint& saved, KimiK3State& state) {
  if (!(saved.geometry == state.geometry) || !(saved.schedule == state.schedule)) {
    throw std::invalid_argument("kimi_k3 reference: the checkpoint and the state are of different models");
  }
  if (saved.tokens.size() > state.tokens.size() ||
      !std::equal(saved.tokens.begin(), saved.tokens.end(), state.tokens.begin())) {
    throw std::invalid_argument("kimi_k3 reference: the checkpoint is not a prefix of the state");
  }
  if (!detail::KdaStatesFit(saved.kda, saved.geometry, saved.schedule)) detail::RefuseDamaged("the checkpoint");
  detail::RequireSoundState(state);
  std::vector<KdaState> kda = saved.kda;  // the copy can throw; the rest cannot
  state.kda = std::move(kda);
  state.tokens.resize(saved.tokens.size());
  detail::CutGlobalRows(state, saved.tokens.size());
}

// Values for parity checks. A pass appends to them, and a pass that an error stops can leave a part.
struct ForwardTrace {
  std::vector<std::vector<float>> attention, mlp;  // sublayer outputs: [layer] rows of [tokens, hidden]
  std::vector<float> output_residual;              // [tokens, hidden]: the raw mix before the final norm
};

namespace detail {

inline std::vector<float> RunLayers(const KimiK3RefWeights& w, std::span<const int> tokens, KimiK3State& state,
                                    AttentionPath path, ForwardTrace* trace) {
  const KimiK3Geometry& g = w.geometry;
  const size_t hidden = size_t(g.hidden), past = state.tokens.size();
  std::vector<BlockResiduals> residuals;
  for (const int id : tokens) {
    const auto row = w.embed.begin() + std::ptrdiff_t(size_t(id) * hidden);
    residuals.emplace_back(g.attn_res_block, g.layers, g.rms_eps,
                           std::vector<float>(row, row + std::ptrdiff_t(hidden)));
  }
  for (int l = 0; l < g.layers; ++l) {
    const LayerWeights& lw = w.layers[size_t(l)];
    GlobalCache& cache = state.global[size_t(l)];
    const bool recurrent = w.schedule.attention[size_t(l)] == AttentionKind::kKda;
    std::vector<std::vector<float>> inputs;
    for (const BlockResiduals& row : residuals) {
      inputs.push_back(RmsNorm(row.AttentionInput(l, lw.attention_read), lw.input_norm, g.rms_eps));
      if (!recurrent) AppendGlobalRow(lw.mla, lw.indexer, g, inputs.back(), cache);
    }
    std::vector<float> attention_rows, mlp_rows;
    for (size_t t = 0; t < tokens.size(); ++t) {
      const std::vector<float> mixed =
          recurrent ? KdaStep(lw.kda, g, state.kda[size_t(l)], inputs[t])
                    : GlobalAttention(lw.mla, lw.indexer, g, inputs[t], cache, int(past + t), path);
      residuals[t].AddAttention(l, mixed);
      const std::vector<float> x = RmsNorm(residuals[t].MlpInput(l, lw.mlp_read), lw.post_attention_norm, g.rms_eps);
      const std::vector<float> y = w.schedule.mlp[size_t(l)] == MlpKind::kDense
                                       ? RunGlu(lw.dense, x, g.situ_gate_cap, g.situ_up_cap)
                                       : LatentMoe(lw.moe, g, x);
      residuals[t].AddMlp(l, y);
      if (!trace) continue;
      attention_rows.insert(attention_rows.end(), mixed.begin(), mixed.end());
      mlp_rows.insert(mlp_rows.end(), y.begin(), y.end());
    }
    if (!trace) continue;
    trace->attention.push_back(std::move(attention_rows));
    trace->mlp.push_back(std::move(mlp_rows));
  }
  std::vector<float> logits;
  for (const BlockResiduals& row : residuals) {
    const std::vector<float> mix = row.Output(w.output_read);
    if (trace) trace->output_residual.insert(trace->output_residual.end(), mix.begin(), mix.end());
    const std::vector<float> out = Multiply(w.lm_head, RmsNorm(mix, w.final_norm, g.rms_eps));
    logits.insert(logits.end(), out.begin(), out.end());
  }
  return logits;
}

}  // namespace detail

// Appends the tokens to the state and returns the logits [tokens, vocab]. When an error stops the pass, the state is the
// same as before the call. The weights are read-only, so several threads can share them with one state each.
inline std::vector<float> Forward(const KimiK3RefWeights& w, std::span<const int> tokens, KimiK3State& state,
                                  AttentionPath path, ForwardTrace* trace = nullptr) {
  RequireShapes(w);
  const KimiK3Geometry& g = w.geometry;
  if (!(state.geometry == g) || !(state.schedule == w.schedule))
    throw std::invalid_argument("kimi_k3 reference: the state is of another model");
  detail::RequireSoundState(state);
  if (tokens.empty()) throw std::invalid_argument("kimi_k3 reference: a pass needs one token or more");
  for (const int id : tokens) {
    if (id < 0 || id >= g.vocab)
      throw std::invalid_argument("kimi_k3 reference: token " + std::to_string(id) + " is not in the vocabulary");
  }
  const size_t past = state.tokens.size();
  if (past + tokens.size() > size_t(g.max_positions))
    throw std::invalid_argument("kimi_k3 reference: the sequence is longer than max_positions");
  std::vector<KdaState> before = state.kda;
  try {
    std::vector<float> logits = detail::RunLayers(w, tokens, state, path, trace);
    state.tokens.insert(state.tokens.end(), tokens.begin(), tokens.end());
    return logits;
  } catch (...) {
    state.kda = std::move(before);
    detail::CutGlobalRows(state, past);
    throw;
  }
}

}  // namespace crucible::kimi_k3
