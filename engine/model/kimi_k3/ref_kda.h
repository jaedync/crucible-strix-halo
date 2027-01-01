// Kimi Delta Attention, one token at a time. The recurrence and the L2 epsilon follow flash-linear-attention (MIT) and the
// pinned Apache-2.0 loaders; docs/THIRD_PARTY.md has the links.
#pragma once

#include "geometry.h"
#include "ref_ops.h"

#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace crucible::kimi_k3 {

inline constexpr float kKdaL2Eps = 1e-6f;  // inside the root of the query and key norms
// Of the head output norm. Both pinned loaders keep this layer default and do not pass rms_norm_eps to it.
inline constexpr float kKdaOutputEps = 1e-5f;

// width = heads x head_dim. No projection has a bias.
struct KdaWeights {
  std::vector<float> q, k, v, g;  // [width, hidden]; g is the full-width output gate
  std::vector<float> b;           // [heads, hidden] write gate
  std::vector<float> f_a, f_b;    // [head_dim, hidden] and [width, head_dim] decay
  std::vector<float> o;           // [hidden, width]
  std::vector<float> conv;        // [3 x width, taps]: the Q, K and V filters, newest tap last
  std::vector<float> a_log;       // one value for each head first; a longer row has a tail without meaning
  std::vector<float> dt_bias;     // [width]
  std::vector<float> o_norm;      // [head_dim], one gain row for all heads
};

struct KdaState {
  std::vector<float> matrix;   // [heads, head_dim (key), head_dim (value)]
  std::vector<float> history;  // [3 x width, taps - 1] projected rows before the filter, oldest first
  KdaState() = default;
  explicit KdaState(const KimiK3Geometry& g) {
    RequireValid(g);
    matrix.assign(size_t(g.KdaWidth()) * size_t(g.kda_head_dim), 0.0f);
    history.assign(3 * size_t(g.KdaWidth()) * size_t(g.kda_conv_taps - 1), 0.0f);
  }
  bool operator==(const KdaState&) const = default;
};

namespace detail {

inline void RequireKda(const KdaWeights& w, std::string_view at, const KimiK3Geometry& g) {
  const size_t hidden = size_t(g.hidden), width = size_t(g.KdaWidth()), heads = size_t(g.kda_heads),
               d = size_t(g.kda_head_dim);
  RequireShape(w.q, at, "q", width, hidden);
  RequireShape(w.k, at, "k", width, hidden);
  RequireShape(w.v, at, "v", width, hidden);
  RequireShape(w.g, at, "g", width, hidden);
  RequireShape(w.b, at, "b", heads, hidden);
  RequireShape(w.f_a, at, "f_a", d, hidden);
  RequireShape(w.f_b, at, "f_b", width, d);
  RequireShape(w.o, at, "o", hidden, width);
  RequireShape(w.conv, at, "conv", 3 * width, size_t(g.kda_conv_taps));
  if (!(w.a_log.size() == d && d > heads)) RequireShape(w.a_log, at, "a_log", heads);
  RequireShape(w.dt_bias, at, "dt_bias", width);
  RequireShape(w.o_norm, at, "o_norm", d);
}

}  // namespace detail

inline std::vector<float> PackConvFilters(const std::vector<float>& q, const std::vector<float>& k,
                                          const std::vector<float>& v) {
  detail::RequireSize(k.size(), q.size(), "the key filter");
  detail::RequireSize(v.size(), q.size(), "the value filter");
  std::vector<float> out = q;
  out.insert(out.end(), k.begin(), k.end());
  out.insert(out.end(), v.begin(), v.end());
  return out;
}

// One step of a causal depthwise convolution. history keeps the last taps - 1 inputs of each channel.
inline std::vector<float> CausalConvStep(std::span<const float> filters, int taps, std::span<float> history,
                                         std::span<const float> x) {
  if (taps < 1) throw std::invalid_argument("kimi_k3 reference: the filter needs one tap or more");
  const size_t past = size_t(taps - 1);
  detail::RequireSize(filters.size(), x.size() * size_t(taps), "the filter");
  detail::RequireSize(history.size(), x.size() * past, "the filter history");
  std::vector<float> y(x.size());
  for (size_t c = 0; c < x.size(); ++c) {
    const float* tap = filters.data() + c * size_t(taps);
    const std::span<float> old = history.subspan(c * past, past);
    y[c] = float(detail::Dot(tap, old.data(), past) + double(tap[past]) * double(x[c]));
    if (past == 0) continue;
    std::rotate(old.begin(), old.begin() + 1, old.end());
    old.back() = x[c];
  }
  return y;
}

// The factor that each key channel of the state keeps, between exp(kda_gate_lower_bound) and 1.
inline std::vector<float> KdaDecay(const KdaWeights& w, const KimiK3Geometry& g, std::span<const float> x) {
  RequireValid(g);
  detail::RequireKda(w, "", g);
  detail::RequireSize(x.size(), size_t(g.hidden), "the KDA input");
  std::vector<float> decay = Multiply(w.f_b, Multiply(w.f_a, x));
  for (size_t i = 0; i < decay.size(); ++i) {
    const double slope = std::exp(double(w.a_log[i / size_t(g.kda_head_dim)]));
    decay[i] =
        float(std::exp(double(g.kda_gate_lower_bound) * Sigmoid(slope * (double(decay[i]) + double(w.dt_bias[i])))));
  }
  return decay;
}

// state = D + beta k (v - D'k)' with D = diag(decay) state: the write replaces what the decayed state holds under key k.
inline void KdaUpdate(std::span<float> state, std::span<const float> decay, std::span<const float> key,
                      std::span<const float> value, float beta) {
  const size_t d = key.size();
  detail::RequireSize(state.size(), d * d, "the KDA matrix");
  detail::RequireSize(decay.size(), d, "the KDA decay");
  detail::RequireSize(value.size(), d, "the KDA value");
  std::vector<double> change(value.begin(), value.end());
  for (size_t i = 0; i < d; ++i) {
    for (size_t j = 0; j < d; ++j) {
      state[i * d + j] *= decay[i];
      change[j] -= double(state[i * d + j]) * double(key[i]);
    }
  }
  for (size_t i = 0; i < d; ++i) {
    for (size_t j = 0; j < d; ++j)
      state[i * d + j] = float(double(state[i * d + j]) + double(beta) * double(key[i]) * change[j]);
  }
}

inline std::vector<float> KdaStep(const KdaWeights& w, const KimiK3Geometry& g, KdaState& state,
                                  std::span<const float> x) {
  RequireValid(g);
  detail::RequireKda(w, "", g);
  detail::RequireSize(x.size(), size_t(g.hidden), "the KDA input");
  const size_t width = size_t(g.KdaWidth()), d = size_t(g.kda_head_dim);
  detail::RequireShape(state.matrix, "", "the KDA matrix", width, d);
  detail::RequireShape(state.history, "", "the KDA history", 3 * width, size_t(g.kda_conv_taps - 1));
  std::vector<float> projected = Multiply(w.q, x);
  for (const std::vector<float>* p : {&w.k, &w.v}) {
    const std::vector<float> row = Multiply(*p, x);
    projected.insert(projected.end(), row.begin(), row.end());
  }
  std::vector<float> qkv = CausalConvStep(w.conv, g.kda_conv_taps, state.history, projected);
  for (float& a : qkv) a = float(double(a) * Sigmoid(a));
  for (size_t at = 0; at < 2 * width; at += d) {  // the query and key heads; the value has no norm
    const double scale = 1.0 / std::sqrt(detail::Dot(&qkv[at], &qkv[at], d) + double(kKdaL2Eps));
    for (size_t i = at; i < at + d; ++i) qkv[i] = float(double(qkv[i]) * scale);
  }
  const std::vector<float> decay = KdaDecay(w, g, x), write = Multiply(w.b, x), gate = Multiply(w.g, x);
  const std::span<const float> q = std::span(qkv).first(width), k = std::span(qkv).subspan(width, width),
                               v = std::span(qkv).last(width);
  std::vector<float> mixed;
  for (size_t h = 0; h < size_t(g.kda_heads); ++h) {
    const std::span<float> matrix = std::span(state.matrix).subspan(h * d * d, d * d);
    KdaUpdate(matrix, std::span(decay).subspan(h * d, d), k.subspan(h * d, d), v.subspan(h * d, d),
              float(Sigmoid(write[h])));
    std::vector<float> head(d);
    for (size_t j = 0; j < d; ++j) {
      double sum = 0.0;
      for (size_t i = 0; i < d; ++i) sum += double(matrix[i * d + j]) * double(q[h * d + i]);
      head[j] = float(sum / std::sqrt(double(d)));
    }
    head = RmsNorm(head, w.o_norm, kKdaOutputEps);
    mixed.insert(mixed.end(), head.begin(), head.end());
  }
  for (size_t i = 0; i < width; ++i) mixed[i] = float(double(mixed[i]) * Sigmoid(gate[i]));
  return Multiply(w.o, mixed);
}

}  // namespace crucible::kimi_k3
