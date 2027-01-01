// A whole Kimi K3 text model on the CPU for small synthetic weights: the weight container with its shape check, the state of
// one sequence, and a forward pass that prefills and decodes.
#pragma once

#include "geometry.h"
#include "ref_attention.h"
#include "ref_attn_res.h"
#include "ref_kda.h"
#include "ref_moe.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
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

inline void RequireRead(const ResidualRead& read, std::string_view at, std::string_view name, size_t hidden) {
  const std::string part = std::string(at) + std::string(name);
  RequireShape(read.norm, part, ".norm", hidden);
  RequireShape(read.projection, part, ".projection", hidden);
}

}  // namespace detail

inline void RequireShapes(const KimiK3RefWeights& w) {
  const KimiK3Geometry& g = w.geometry;
  RequireValid(g);
  RequireMatches(g, w.schedule);
  const size_t hidden = size_t(g.hidden);
  detail::RequireShape(w.embed, "", "embed", size_t(g.vocab), hidden);
  if (w.layers.size() != size_t(g.layers))
    throw std::invalid_argument("kimi_k3 reference: layers has another count than the geometry");
  for (size_t l = 0; l < w.layers.size(); ++l) {
    const LayerWeights& lw = w.layers[l];
    const std::string at = "layer " + std::to_string(l) + " ";
    detail::RequireShape(lw.input_norm, at, "input_norm", hidden);
    detail::RequireShape(lw.post_attention_norm, at, "post_attention_norm", hidden);
    detail::RequireRead(lw.attention_read, at, "attention_read", hidden);
    detail::RequireRead(lw.mlp_read, at, "mlp_read", hidden);
    if (w.schedule.attention[l] == AttentionKind::kKda) {
      detail::RequireKda(lw.kda, at + "kda.", g);
    } else {
      detail::RequireMla(lw.mla, at + "mla.", g);
      if (g.HasDsa()) detail::RequireIndexer(lw.indexer, at + "indexer.", g);
    }
    if (w.schedule.mlp[l] == MlpKind::kDense) {
      detail::RequireGlu(lw.dense, at, "dense", g.hidden, g.dense_intermediate);
    } else {
      detail::RequireMoe(lw.moe, at + "moe.", g);
    }
  }
  detail::RequireRead(w.output_read, "", "output_read", hidden);
  detail::RequireShape(w.final_norm, "", "final_norm", hidden);
  detail::RequireShape(w.lm_head, "", "lm_head", size_t(g.vocab), hidden);
}

// One sequence. Each layer uses its KDA state or its global cache; the other one stays empty. A state has no record of the
// weights: use one state and its checkpoints with one weight set only.
struct KimiK3State {
  KimiK3Geometry geometry;
  KimiK3Schedule schedule;
  std::vector<int> tokens;
  std::vector<KdaState> kda;
  std::vector<GlobalCache> global;
  KimiK3State(const KimiK3Geometry& g, const KimiK3Schedule& s) : geometry(g), schedule(s) {
    RequireMatches(g, s);
    kda.resize(size_t(g.layers));
    global.resize(size_t(g.layers));
    for (size_t l = 0; l < kda.size(); ++l) {
      if (s.attention[l] == AttentionKind::kKda) kda[l] = KdaState(g);
    }
  }
  bool operator==(const KimiK3State&) const = default;
};

// The recurrent part of a state at a token prefix. A recurrent state cannot go back, and a cache of token rows can: a
// restore cuts the rows that the slot still has. Equal token IDs do not prove that those rows are of the same pass: a
// later pass can use another attention path, and one rounding difference can change a route. So the checkpoint also has
// a digest of the rows, which has a fixed size like the rest of it.
struct KimiK3Checkpoint {
  KimiK3Geometry geometry;
  KimiK3Schedule schedule;
  std::vector<int> tokens;
  std::vector<KdaState> kda;
  uint64_t rows_digest = 0;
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

inline bool IsFinite(std::span<const float> values) {
  return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

inline bool IsFinite(const std::vector<KdaState>& kda) {
  return std::all_of(kda.begin(), kda.end(),
                     [](const KdaState& layer) { return IsFinite(layer.matrix) && IsFinite(layer.history); });
}

inline bool IsFinite(const KimiK3State& state) {
  return IsFinite(state.kda) && std::all_of(state.global.begin(), state.global.end(), [](const GlobalCache& cache) {
           return IsFinite(cache.rows) && IsFinite(cache.index);
         });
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
  if (!IsFinite(state)) throw std::invalid_argument("kimi_k3 reference: the state has a value that is not finite");
}

// Of the global rows of the first tokens, over the bits of each value. Each step maps different digests to different
// digests, so one changed value always changes the result. Two sets of rows with more changes share a digest with a
// chance of about 2^-64.
inline uint64_t DigestGlobalRows(const KimiK3State& state, size_t tokens) {
  uint64_t digest = 0;
  const auto add = [&](const std::vector<float>& values, size_t row) {
    for (size_t i = 0; i < tokens * row; ++i) {
      digest = (digest ^ std::bit_cast<uint32_t>(values[i])) * 0x9E3779B97F4A7C15ull;
      digest ^= digest >> 32;
    }
  };
  for (size_t l = 0; l < state.global.size(); ++l) {
    if (state.schedule.attention[l] == AttentionKind::kKda) continue;
    add(state.global[l].rows, CacheRowWidth(state.geometry));
    add(state.global[l].index, size_t(state.geometry.index_head_dim));
  }
  return digest;
}

inline void CutGlobalRows(KimiK3State& state, size_t tokens) {
  for (GlobalCache& cache : state.global) {
    cache.rows.resize(std::min(cache.rows.size(), tokens * CacheRowWidth(state.geometry)));
    cache.index.resize(std::min(cache.index.size(), tokens * size_t(state.geometry.index_head_dim)));
  }
}

}  // namespace detail

inline KimiK3Checkpoint SaveCheckpoint(const KimiK3State& state) {
  detail::RequireSoundState(state);
  return {state.geometry, state.schedule, state.tokens, state.kda,
          detail::DigestGlobalRows(state, state.tokens.size())};
}

// Gives back exactly the state of the save, or throws and changes nothing. After a refusal, run the tokens again.
inline void RestoreCheckpoint(const KimiK3Checkpoint& saved, KimiK3State& state) {
  if (!(saved.geometry == state.geometry) || !(saved.schedule == state.schedule)) {
    throw std::invalid_argument("kimi_k3 reference: the checkpoint and the state are of different models");
  }
  if (saved.tokens.size() > state.tokens.size() ||
      !std::equal(saved.tokens.begin(), saved.tokens.end(), state.tokens.begin())) {
    throw std::invalid_argument("kimi_k3 reference: the checkpoint is not a prefix of the state");
  }
  if (!detail::KdaStatesFit(saved.kda, saved.geometry, saved.schedule)) detail::RefuseDamaged("the checkpoint");
  if (!detail::IsFinite(saved.kda))
    throw std::invalid_argument("kimi_k3 reference: the checkpoint has a value that is not finite");
  detail::RequireSoundState(state);
  if (detail::DigestGlobalRows(state, saved.tokens.size()) != saved.rows_digest)
    throw std::invalid_argument("kimi_k3 reference: the slot has other rows for the tokens of the checkpoint");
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

// Appends the tokens to the state and returns the logits [tokens, vocab]. When an error stops the pass, or when a logit
// or a new state value is not finite, the function throws and the state is the same as before the call. The weights are
// read-only, so several threads can share them with one state each.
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
    if (!detail::IsFinite(logits) || !detail::IsFinite(state))
      throw std::runtime_error("kimi_k3 reference: the pass gave a value that is not finite");
    state.tokens.insert(state.tokens.end(), tokens.begin(), tokens.end());
    return logits;
  } catch (...) {
    state.kda = std::move(before);
    detail::CutGlobalRows(state, past);
    throw;
  }
}

}  // namespace crucible::kimi_k3
