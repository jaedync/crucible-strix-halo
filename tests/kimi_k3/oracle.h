// Independent FP64 oracle for the Kimi K3 reference. It evaluates a whole sequence at once and keeps no state, and it
// uses another formula than the engine headers for each part:
//   - KDA: the output as a sum over source tokens, from a row vector that runs backwards. The matrix S is
//     read with unit vectors and is never updated in place.
//   - AttnRes: each source is a sum over the list of all sublayer outputs, from the block boundaries.
//   - Global attention: one joined key with a -infinity mask, no gather and no absorbed query.
//   - Top-k: membership by counting the better entries, no sort.
// It reads only the weight containers and the geometry from the engine.
#pragma once

#include "fixture.h"

#include <cmath>
#include <limits>
#include <vector>

namespace kimi_k3_test::oracle {

using Row = std::vector<double>;
using Rows = std::vector<Row>;

inline Row Mul(const std::vector<float>& w, const Row& x) {
  Row y(w.size() / x.size(), 0.0);
  for (size_t i = 0; i < w.size(); ++i) y[i / x.size()] += double(w[i]) * x[i % x.size()];
  return y;
}

inline double Logistic(double x) {
  const double e = std::exp(-std::fabs(x));  // at most 1, so neither sign of x cancels or overflows
  return (x < 0.0 ? e : 1.0) / (1.0 + e);
}

inline Row Rms(const Row& x, const std::vector<float>& gain, double eps) {
  double power = 0.0;
  for (double v : x) power += v * v / double(x.size());
  Row y(x.size());
  for (size_t i = 0; i < x.size(); ++i) y[i] = double(gain[i]) * x[i] / std::sqrt(power + eps);
  return y;
}

// 1 for each of the k best entries: an entry is in when fewer than k entries beat it. A lower ID wins a tie.
inline std::vector<char> BestK(const Row& score, int k) {
  std::vector<char> in(score.size(), 0);
  for (size_t i = 0; i < score.size(); ++i) {
    int better = 0;
    for (size_t j = 0; j < score.size(); ++j) better += score[j] > score[i] || (score[j] == score[i] && j < i);
    in[i] = better < k;
  }
  return in;
}

inline Row Situ(const k3::GluMlp& m, const Row& x, const k3::KimiK3Geometry& g) {
  Row gate = Mul(m.gate, x), up = Mul(m.up, x);
  const double a = g.situ_gate_cap, b = g.situ_up_cap;
  for (size_t i = 0; i < gate.size(); ++i) {
    gate[i] = a * std::tanh(gate[i] / a) * Logistic(gate[i]) * b * std::tanh(up[i] / b);
  }
  return Mul(m.down, gate);
}

struct KdaResult {
  Rows out, matrix, history;  // [token]; matrix and history use the layout of the engine state after that token
};

inline KdaResult Kda(const k3::KdaWeights& w, const Rows& x, const k3::KimiK3Geometry& g) {
  const int T = int(x.size()), H = g.kda_heads, D = g.kda_head_dim, taps = g.kda_conv_taps, width = H * D;
  Rows raw[3], qkv[3], decay(x.size()), beta(x.size());
  KdaResult result;
  const std::vector<float>* proj[3] = {&w.q, &w.k, &w.v};
  for (int p = 0; p < 3; ++p) {
    for (const Row& row : x) raw[p].push_back(Mul(*proj[p], row));
    for (int t = 0; t < T; ++t) {
      Row y(size_t(width), 0.0);
      for (int c = 0; c < width; ++c) {
        for (int lag = 0; lag < taps && lag <= t; ++lag) {
          y[size_t(c)] +=
              double(w.conv[size_t(((p * width + c) + 1) * taps - 1 - lag)]) * raw[p][size_t(t - lag)][size_t(c)];
        }
        y[size_t(c)] *= Logistic(y[size_t(c)]);
      }
      for (int h = 0; h < H && p < 2; ++h) {
        double ss = 1e-6;
        for (int d = 0; d < D; ++d) ss += y[size_t(h * D + d)] * y[size_t(h * D + d)];
        for (int d = 0; d < D; ++d) y[size_t(h * D + d)] /= std::sqrt(ss);
      }
      qkv[p].push_back(y);
    }
  }
  for (int t = 0; t < T; ++t) {
    decay[size_t(t)] = Mul(w.f_b, Mul(w.f_a, x[size_t(t)]));
    for (int i = 0; i < width; ++i) {
      const double f = decay[size_t(t)][size_t(i)] + double(w.dt_bias[size_t(i)]);
      decay[size_t(t)][size_t(i)] =
          std::exp(double(g.kda_gate_lower_bound) * Logistic(std::exp(double(w.a_log[size_t(i / D)])) * f));
    }
    beta[size_t(t)] = Mul(w.b, x[size_t(t)]);
    for (double& b : beta[size_t(t)]) b = Logistic(b);
  }
  // p' S after token t, for one head: p goes backwards through the writes.
  const auto read = [&](int t, int h, Row p) {
    const size_t at = size_t(h * D);
    Row head(size_t(D), 0.0);
    for (int s = t; s >= 0; --s) {
      double hit = 0.0;
      for (int d = 0; d < D; ++d) hit += p[size_t(d)] * qkv[1][size_t(s)][at + size_t(d)];
      hit *= beta[size_t(s)][size_t(h)];
      for (int d = 0; d < D; ++d) {
        head[size_t(d)] += hit * qkv[2][size_t(s)][at + size_t(d)];
        p[size_t(d)] = (p[size_t(d)] - hit * qkv[1][size_t(s)][at + size_t(d)]) * decay[size_t(s)][at + size_t(d)];
      }
    }
    return head;
  };
  for (int t = 0; t < T; ++t) {
    Row mixed, matrix, history;
    for (int h = 0; h < H; ++h) {
      const auto query = qkv[0][size_t(t)].begin() + long(h) * D;
      Row head = read(t, h, Row(query, query + D));
      for (double& a : head) a /= std::sqrt(double(D));
      head = Rms(head, w.o_norm, 1e-5);  // a fixed epsilon in both upstream loaders, not rms_norm_eps
      mixed.insert(mixed.end(), head.begin(), head.end());
      for (int i = 0; i < D; ++i) {  // a unit query reads one row of S
        Row unit(size_t(D), 0.0);
        unit[size_t(i)] = 1.0;
        const Row row = read(t, h, unit);
        matrix.insert(matrix.end(), row.begin(), row.end());
      }
    }
    for (int p = 0; p < 3; ++p) {
      for (int c = 0; c < width; ++c) {
        for (int lag = taps - 2; lag >= 0; --lag)
          history.push_back(lag <= t ? raw[p][size_t(t - lag)][size_t(c)] : 0.0);
      }
    }
    const Row gate = Mul(w.g, x[size_t(t)]);
    for (size_t i = 0; i < mixed.size(); ++i) mixed[i] *= Logistic(gate[i]);
    result.out.push_back(Mul(w.o, mixed));
    result.matrix.push_back(matrix);
    result.history.push_back(history);
  }
  return result;
}

inline Rows Global(const k3::LayerWeights& lw, const Rows& x, const k3::KimiK3Geometry& g) {
  const k3::MlaWeights& w = lw.mla;
  const int T = int(x.size()), H = g.mla_heads, N = g.qk_nope_dim, E = g.qk_extra_dim, V = g.v_dim;
  Rows q_c, q, k(static_cast<size_t>(T)), v(static_cast<size_t>(T)), index_key, out;
  for (int t = 0; t < T; ++t) {
    q_c.push_back(Rms(Mul(w.q_a, x[size_t(t)]), w.q_a_norm, g.rms_eps));
    q.push_back(Mul(w.q_b, q_c.back()));
    const Row kv = Mul(w.kv_a, x[size_t(t)]);
    const Row latent = Rms(Row(kv.begin(), kv.begin() + g.kv_rank), w.kv_a_norm, g.rms_eps);
    const Row wide = Mul(w.kv_b, latent);
    for (int h = 0; h < H; ++h) {
      const auto head = wide.begin() + long(h) * (N + V);
      k[size_t(t)].insert(k[size_t(t)].end(), head, head + N);
      k[size_t(t)].insert(k[size_t(t)].end(), kv.begin() + g.kv_rank, kv.end());  // one extra key for all heads
      v[size_t(t)].insert(v[size_t(t)].end(), head + N, head + N + V);
    }
    if (!g.HasDsa()) continue;
    Row key = Mul(lw.indexer.wk, x[size_t(t)]);
    double mean = 0.0, var = 0.0;
    for (double a : key) mean += a / double(key.size());
    for (double a : key) var += (a - mean) * (a - mean) / double(key.size());
    for (size_t i = 0; i < key.size(); ++i) {
      key[i] = (key[i] - mean) / std::sqrt(var + g.rms_eps) * double(lw.indexer.k_norm_gain[i]) +
               double(lw.indexer.k_norm_bias[i]);
    }
    index_key.push_back(key);
  }
  for (int t = 0; t < T; ++t) {
    std::vector<char> visible(size_t(T), 0);
    for (int s = 0; s <= t; ++s) visible[size_t(s)] = 1;
    if (g.HasDsa()) {
      const Row iq = Mul(lw.indexer.wq_b, q_c[size_t(t)]), head_weight = Mul(lw.indexer.weights_proj, x[size_t(t)]);
      Row score(size_t(t + 1), 0.0);
      for (int s = 0; s <= t; ++s) {
        for (int j = 0; j < g.index_heads; ++j) {
          double dot = 0.0;
          for (int d = 0; d < g.index_head_dim; ++d)
            dot += iq[size_t(j * g.index_head_dim + d)] * index_key[size_t(s)][size_t(d)];
          score[size_t(s)] += head_weight[size_t(j)] * std::max(dot, 0.0);
        }
      }
      // The contract ranks the scaled score as one FP32 value.
      for (double& a : score) a = double(float(a / std::sqrt(double(g.index_heads * g.index_head_dim))));
      const std::vector<char> in = BestK(score, g.index_topk);
      for (int s = 0; s <= t; ++s) visible[size_t(s)] = in[size_t(s)];
    }
    Row mixed;
    for (int h = 0; h < H; ++h) {
      Row logit(size_t(T), -std::numeric_limits<double>::infinity()), head(size_t(V), 0.0);
      double top = -std::numeric_limits<double>::infinity(), total = 0.0;
      for (int s = 0; s < T; ++s) {
        if (!visible[size_t(s)]) continue;
        double dot = 0.0;
        for (int d = 0; d < N + E; ++d)
          dot += q[size_t(t)][size_t(h * (N + E) + d)] * k[size_t(s)][size_t(h * (N + E) + d)];
        logit[size_t(s)] = dot / std::sqrt(double(N + E));
        top = std::max(top, logit[size_t(s)]);
      }
      for (double& l : logit) total += l = std::exp(l - top);
      for (int s = 0; s < T; ++s) {
        for (int d = 0; d < V; ++d) head[size_t(d)] += logit[size_t(s)] / total * v[size_t(s)][size_t(h * V + d)];
      }
      mixed.insert(mixed.end(), head.begin(), head.end());
    }
    const Row gate = Mul(w.gate, x[size_t(t)]);
    for (size_t i = 0; i < mixed.size(); ++i) mixed[i] *= Logistic(gate[i]);
    out.push_back(Mul(w.o, mixed));
  }
  return out;
}

inline Row Moe(const k3::LatentMoeWeights& w, const Row& x, const k3::KimiK3Geometry& g) {
  const Row logits = Mul(w.router, x), latent = Mul(w.reduce, x);
  Row ranked(logits.size()), sum(size_t(g.latent_dim), 0.0);
  // The contract ranks the sum of an FP32 sigmoid and the FP32 bias as one FP32 value. The weights below stay in FP64.
  for (size_t e = 0; e < logits.size(); ++e)
    ranked[e] = double(float(Logistic(double(float(logits[e])))) + w.correction_bias[e]);
  const std::vector<char> in = BestK(ranked, g.experts_per_token);
  double total = 0.0;
  for (size_t e = 0; e < logits.size(); ++e) total += in[e] ? Logistic(logits[e]) : 0.0;
  if (!g.renormalize_routes) total = 1.0;
  for (size_t e = 0; e < logits.size(); ++e) {
    if (!in[e]) continue;
    const Row y = Situ(w.experts[e], latent, g);
    for (size_t i = 0; i < sum.size(); ++i) sum[i] += Logistic(logits[e]) / total * double(g.route_scale) * y[i];
  }
  Row out = Mul(w.expand, Rms(sum, w.norm, g.rms_eps));
  const Row shared = Situ(w.shared, x, g);
  for (size_t i = 0; i < out.size(); ++i) out[i] += shared[i];
  return out;
}

// Mix of the raw sources before sublayer `done` (2 sublayers for each layer) of the list `outputs`; outputs[0] is the
// embedding. attention: the read comes before the attention of its layer, so a boundary layer does not see its own block.
inline Row ReadResiduals(const Rows& outputs, int layer, bool attention, const k3::ResidualRead& read,
                         const k3::KimiK3Geometry& g) {
  // The last source is the block that is still open. A boundary read for attention still has the previous block open.
  const int open = attention ? (layer + g.attn_res_block - 1) / g.attn_res_block : layer / g.attn_res_block + 1;
  Rows sources(size_t(open + 1), Row(outputs[0].size(), 0.0));
  for (size_t n = 0; n < outputs.size(); ++n) {
    const int block = n == 0 ? 0 : int((n - 1) / 2) / g.attn_res_block + 1;
    for (size_t i = 0; i < outputs[n].size(); ++i) sources[size_t(block)][i] += outputs[n][i];
  }
  Row weight;
  double top = -std::numeric_limits<double>::infinity(), total = 0.0;
  for (const Row& s : sources) {
    weight.push_back(Mul(read.projection, Rms(s, read.norm, g.rms_eps))[0]);
    top = std::max(top, weight.back());
  }
  for (double& p : weight) total += p = std::exp(p - top);
  Row out(outputs[0].size(), 0.0);
  for (size_t s = 0; s < sources.size(); ++s) {
    for (size_t i = 0; i < out.size(); ++i) out[i] += weight[s] / total * sources[s][i];
  }
  return out;
}

struct Result {
  std::vector<Rows> attention, mlp;              // [layer][token][hidden]
  std::vector<Rows> attention_input, mlp_input;  // what each sublayer read, after its norm
  std::vector<KdaResult> kda;                    // [layer]; empty for a global layer
  Rows residual, logits;                         // residual: the raw mix before the final norm
};

inline Result Run(const k3::KimiK3RefWeights& w, const std::vector<int>& tokens) {
  const k3::KimiK3Geometry& g = w.geometry;
  std::vector<Rows> outputs;  // [token][sublayer output][hidden]
  for (int id : tokens) {
    const auto row = w.embed.begin() + long(id) * g.hidden;
    outputs.push_back({Row(row, row + g.hidden)});
  }
  Result result;
  for (int l = 0; l < g.layers; ++l) {
    const k3::LayerWeights& lw = w.layers[size_t(l)];
    Rows x;
    for (const Rows& o : outputs)
      x.push_back(Rms(ReadResiduals(o, l, true, lw.attention_read, g), lw.input_norm, g.rms_eps));
    const bool recurrent = w.schedule.attention[size_t(l)] == k3::AttentionKind::kKda;
    result.kda.push_back(recurrent ? Kda(lw.kda, x, g) : KdaResult{});
    const Rows y = recurrent ? result.kda.back().out : Global(lw, x, g);
    result.attention.push_back(y);
    result.attention_input.push_back(x);
    Rows z, mlp_input;
    for (size_t t = 0; t < tokens.size(); ++t) {
      outputs[t].push_back(y[t]);
      const Row in = Rms(ReadResiduals(outputs[t], l, false, lw.mlp_read, g), lw.post_attention_norm, g.rms_eps);
      z.push_back(w.schedule.mlp[size_t(l)] == k3::MlpKind::kDense ? Situ(lw.dense, in, g) : Moe(lw.moe, in, g));
      outputs[t].push_back(z.back());
      mlp_input.push_back(in);
    }
    result.mlp.push_back(z);
    result.mlp_input.push_back(mlp_input);
  }
  for (const Rows& o : outputs) {
    result.residual.push_back(ReadResiduals(o, g.layers - 1, false, w.output_read, g));
    result.logits.push_back(Mul(w.lm_head, Rms(result.residual.back(), w.final_norm, g.rms_eps)));
  }
  return result;
}

inline double MaxRelDiff(std::span<const float> a, const Row& b) {
  if (a.size() != b.size()) return INFINITY;
  double scale = 1e-3, worst = 0.0;
  for (double x : b) scale = std::max(scale, std::fabs(x));
  for (size_t i = 0; i < b.size(); ++i) {
    const double d = std::fabs(double(a[i]) - b[i]) / scale;
    if (!std::isfinite(d)) return INFINITY;
    worst = std::max(worst, d);
  }
  return worst;
}

}  // namespace kimi_k3_test::oracle
