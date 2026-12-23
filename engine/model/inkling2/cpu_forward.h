// Exact host C++20 FP32/BF16 reference oracle for inkling2_loop (Inkling 2 Mini / Tiny).
// Matches upstream transformers models/inkling2_loop/modeling_inkling2_loop.py layer by layer,
// including prefill and cached incremental single-token decode equivalence.
#pragma once

#include "../../layers/ablation_core.h"
#include "geometry.h"
#include "pack_reader.h"
#include "state.h"
#include "tensors.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::inkling2 {

struct MessageGateWeights {
  std::vector<float> down;    // [gate_rank, 2*D]
  std::vector<float> gain;    // [D, gate_rank]
  std::vector<float> forget;  // [D, gate_rank]
};

struct LayerWeights {
  bool is_full = false;
  bool is_loop = false;
  std::vector<float> attn_query;  // empty for L0; [D] sliding; [3*D] full
  std::vector<float> mlp_query;   // [D]

  std::vector<float> input_norm;    // sliding only [D]
  std::vector<float> q_input_norm;  // full only [D]
  std::vector<float> k_input_norm;  // full only [D]
  std::vector<float> v_input_norm;  // full only [D]
  std::vector<float> mlp_norm;      // [D]

  std::vector<float> wq;          // [q_dim, D]
  std::vector<float> wk;          // [kv_dim, D]
  std::vector<float> wv;          // [kv_dim, D]
  std::vector<float> wo;          // [D, q_dim]
  std::vector<float> gate_attn;   // [q_dim, D]
  std::vector<float> wr;          // [q_heads * d_rel, D]
  std::vector<float> sink_proj;   // [q_heads, D]
  std::vector<float> q_clip_s;    // [q_heads * head_dim]
  std::vector<float> rel_clip_s;  // [q_heads * d_rel]
  std::vector<float> rel_proj;    // [d_rel, rel_extent]

  std::vector<float> k_sconv_w;       // sliding: [kv_dim, K]; full: static_w [K, kv_dim]
  std::vector<float> k_sconv_dyn;     // full: [kv_heads * K, D]
  std::vector<float> v_sconv_w;       // sliding: [kv_dim, K]; full: static_w [K, kv_dim]
  std::vector<float> v_sconv_dyn;     // full: [kv_heads * K, D]
  std::vector<float> post_attn_conv;  // [D, K]
  std::vector<float> post_mlp_conv;   // [D, K]

  std::vector<float> router_w;     // [E, D]
  std::vector<float> router_bias;  // [E]
  std::vector<float> gate_up;      // de-interleaved [E, 2*I, D]
  std::vector<float> down;         // [E, D, I]

  MessageGateWeights ctrl_q, ctrl_k, ctrl_v, ctrl_mlp;
};

struct Inkling2Weights {
  Inkling2Geometry geom;
  std::vector<float> embed;          // [vocab, D]
  std::vector<float> embed_norm;     // [D]
  std::vector<float> final_norm;     // [D]
  std::vector<float> output_query;   // [D]
  std::vector<float> message_query;  // [L_loop, 4, D] in [q, k, v, mlp] order
  std::vector<float> unembed;        // sliced [unpadded_vocab, D]
  std::vector<LayerWeights> layers;
};

// Packed matrices stay in the checkpoint until the device upload. In particular,
// expanding every expert on the host would exhaust shared memory on Mini.
inline Inkling2Weights LoadFloatWeights(st::Checkpoint& ck, const Inkling2Geometry& g, const PackSummary& pack) {
  Inkling2Weights w;
  w.geom = g;
  const size_t D = size_t(g.hidden);
  if (!pack.quantized_embed) w.embed = LoadTensorF32(ck, "model.llm.embed.weight", size_t(g.vocab) * D);
  w.embed_norm = LoadTensorF32(ck, "model.llm.embed_norm.weight", D);
  w.final_norm = LoadTensorF32(ck, "model.llm.norm.weight", D);
  w.output_query = LoadTensorF32(ck, "model.llm.attn_res.output_query", D);

  if (!pack.unembed_k && !pack.bf16_head) {
    const st::TensorInfo uh = detail::RequireTensor(ck, "model.llm.unembed.weight");
    if (uh.shape.size() != 2 || uh.shape[0] < g.unpadded_vocab || uh.shape[1] != g.hidden) {
      throw std::runtime_error("inkling2: unembed.weight shape mismatch");
    }
    auto full_unembed = LoadTensorF32(ck, "model.llm.unembed.weight", size_t(uh.shape[0]) * D);
    w.unembed.assign(full_unembed.begin(), full_unembed.begin() + ptrdiff_t(size_t(g.unpadded_vocab) * D));
  }

  if (g.loop_passes > 1) {
    const auto q_mlp = LoadTensorF32(ck, "model.llm.middle_cycle_cross_pass_queries", size_t(2 * g.LoopLen()) * D);
    const auto kv = LoadTensorF32(ck, "model.llm.middle_cycle_cross_pass_kv_queries", size_t(2 * g.LoopLen()) * D);
    w.message_query.resize(size_t(g.LoopLen()) * 4 * D);
    MergeCrossPassQueries(q_mlp.data(), kv.data(), g.LoopLen(), g.hidden, w.message_query.data());
  }

  const size_t q_dim = size_t(g.q_heads * g.head_dim);
  const size_t kv_dim = size_t(g.kv_heads * g.head_dim);
  const size_t r_dim = size_t(g.q_heads * g.d_rel);
  w.layers.resize(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    LayerWeights& lw = w.layers[size_t(l)];
    const std::string lp = "model.llm.layers." + std::to_string(l) + ".";
    lw.is_full = g.IsFullAttn(l);
    lw.is_loop = g.IsLoopLayer(l);
    lw.mlp_query = LoadTensorF32(ck, "model.llm.attn_res.mlp_queries." + std::to_string(l), D);
    if (l > 0) {
      const std::string qn = "model.llm.attn_res.attn_queries." + std::to_string(AttnQueryIndexForLayer(l));
      lw.attn_query = LoadTensorF32(ck, qn, lw.is_full ? 3 * D : D);
    }
    if (!pack.Exl3Attention()) {
      lw.wq = LoadTensorF32(ck, lp + "attn.wq_du.weight", q_dim * D);
      lw.wk = LoadTensorF32(ck, lp + "attn.wk_dv.weight", kv_dim * D);
      lw.wv = LoadTensorF32(ck, lp + "attn.wv_dv.weight", kv_dim * D);
      lw.wo = LoadTensorF32(ck, lp + "attn.wo_ud.weight", D * q_dim);
      lw.gate_attn = LoadTensorF32(ck, lp + "attn.gate_attn.weight", q_dim * D);
      lw.wr = LoadTensorF32(ck, lp + "attn.wr_du.weight", r_dim * D);
    }
    lw.sink_proj = LoadTensorF32(ck, lp + "attn.attn_sink_proj.weight", size_t(g.q_heads) * D);
    lw.q_clip_s = LoadTensorF32(ck, lp + "attn.q_l2_clip.scale", q_dim);
    lw.rel_clip_s = LoadTensorF32(ck, lp + "attn.rel_l2_clip.scale", r_dim);
    const int rel_ext = lw.is_full ? g.rel_extent : g.sliding_window;
    lw.rel_proj = LoadTensorF32(ck, lp + "attn.rel_logits_proj.proj", size_t(g.d_rel * rel_ext));
    if (lw.is_full) {
      lw.q_input_norm = LoadTensorF32(ck, lp + "q_input_norm.weight", D);
      lw.k_input_norm = LoadTensorF32(ck, lp + "k_input_norm.weight", D);
      lw.v_input_norm = LoadTensorF32(ck, lp + "v_input_norm.weight", D);
      lw.k_sconv_w = LoadTensorF32(ck, lp + "attn.k_sconv.static_w", size_t(g.sconv_kernel) * kv_dim);
      lw.k_sconv_dyn = LoadTensorF32(ck, lp + "attn.k_sconv.weight_proj", size_t(g.kv_heads * g.sconv_kernel) * D);
      lw.v_sconv_w = LoadTensorF32(ck, lp + "attn.v_sconv.static_w", size_t(g.sconv_kernel) * kv_dim);
      lw.v_sconv_dyn = LoadTensorF32(ck, lp + "attn.v_sconv.weight_proj", size_t(g.kv_heads * g.sconv_kernel) * D);
    } else {
      lw.input_norm = LoadTensorF32(ck, lp + "attn_norm.weight", D);
      lw.k_sconv_w = LoadTensorF32(ck, lp + "attn.k_sconv.weight", kv_dim * size_t(g.sconv_kernel));
      lw.v_sconv_w = LoadTensorF32(ck, lp + "attn.v_sconv.weight", kv_dim * size_t(g.sconv_kernel));
    }
    lw.mlp_norm = LoadTensorF32(ck, lp + "mlp_norm.weight", D);
    lw.post_attn_conv = LoadTensorF32(ck, lp + "attn_sconv.weight", D * size_t(g.sconv_kernel));
    lw.post_mlp_conv = LoadTensorF32(ck, lp + "mlp_sconv.weight", D * size_t(g.sconv_kernel));
    lw.router_w = LoadTensorF32(ck, lp + "mlp.gate.weight", size_t(g.n_experts) * D);
    lw.router_bias = LoadTensorF32(ck, lp + "mlp.gate.bias", size_t(g.n_experts));

    if (pack.format == PackFormat::kDenseBf16) {
      const size_t w13_elems = size_t(g.n_experts) * size_t(2 * g.moe_inter) * D;
      const auto w13_raw = LoadTensorF32(ck, lp + "mlp.experts.w13_weight", w13_elems);
      lw.gate_up.resize(w13_elems);
      DeinterleaveGateUp(w13_raw.data(), g.n_experts, 2 * g.moe_inter, g.hidden, lw.gate_up.data());
      lw.down = LoadTensorF32(ck, lp + "mlp.experts.w2_weight", size_t(g.n_experts) * D * size_t(g.moe_inter));
    }

    if (lw.is_loop) {
      auto load_ctrl = [&](const char* tag, MessageGateWeights& mg) {
        const std::string cp = lp + "controllers." + tag + ".";
        mg.down = LoadTensorF32(ck, cp + "down_weight", size_t(g.loop_gate_rank) * 2 * D);
        mg.gain = LoadTensorF32(ck, cp + "gain_weight", D * size_t(g.loop_gate_rank));
        mg.forget = LoadTensorF32(ck, cp + "forget_weight", D * size_t(g.loop_gate_rank));
      };
      load_ctrl("attn", lw.ctrl_q);
      load_ctrl("k", lw.ctrl_k);
      load_ctrl("v", lw.ctrl_v);
      load_ctrl("mlp", lw.ctrl_mlp);
    }
  }
  return w;
}

inline Inkling2Weights LoadDenseWeights(st::Checkpoint& ck, const Inkling2Geometry& g) {
  return LoadFloatWeights(ck, g, PackSummary{});
}

namespace ops {

inline float RoundBf16(float x) noexcept { return detail::Bf16BitsToF32(crucible::EmbedF32ToBf16Rne(x)); }

inline void MaybeRoundBf16(std::vector<float>& v, bool enabled) noexcept {
  if (!enabled) return;
  for (float& x : v) x = RoundBf16(x);
}

inline float Sigmoid(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

inline float Softcap(float x, float cap) noexcept { return cap > 0.0f ? std::tanh(x / cap) * cap : x; }

inline void Linear(const float* x, const float* w, int out_dim, int in_dim, float* y) {
  for (int o = 0; o < out_dim; ++o) {
    const float* wr = w + size_t(o) * size_t(in_dim);
    float acc = 0.0f;
    for (int i = 0; i < in_dim; ++i) acc += x[i] * wr[i];
    y[o] = acc;
  }
}

inline void RmsNorm(const float* x, const float* weight, int dim, float eps, float* y) {
  float s = 0.0f;
  for (int i = 0; i < dim; ++i) s += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(s / float(dim) + eps);
  for (int i = 0; i < dim; ++i) y[i] = weight ? (x[i] * inv * weight[i]) : (x[i] * inv);
}

inline void L2ClipHeads(float* x, const float* scale, int heads, int dim, float thr, float log_tau) {
  for (int h = 0; h < heads; ++h) {
    float* p = x + size_t(h) * size_t(dim);
    float sq = 0.0f;
    for (int d = 0; d < dim; ++d) {
      if (scale) p[d] *= scale[size_t(h) * size_t(dim) + size_t(d)];
      sq += p[d] * p[d];
    }
    const float mult = std::min(1.0f, thr / (std::sqrt(sq) + 1e-6f)) * log_tau;
    for (int d = 0; d < dim; ++d) p[d] *= mult;
  }
}

inline float LogScaleTau(int pos, float n_floor, float alpha) noexcept {
  const float ratio = std::max(1.0f, float(pos + 1) / n_floor);
  return 1.0f + alpha * std::log(ratio);
}

// Single-head BlockAttentionResidual / MessageAttentionResidual over [blocks..., partial] for one token.
inline void AttnResMix(const std::vector<const float*>& sources, const float* queries, int n_queries, int dim,
                       float eps, float* out) {
  const int n_src = int(sources.size());
  std::vector<float> normed(size_t(n_src) * size_t(dim));
  for (int s = 0; s < n_src; ++s) RmsNorm(sources[size_t(s)], nullptr, dim, eps, normed.data() + size_t(s) * size_t(dim));

  const float scale = 1.0f / std::sqrt(float(dim));
  std::vector<float> scores(static_cast<size_t>(n_src));
  for (int q = 0; q < n_queries; ++q) {
    const float* qv = queries + size_t(q) * size_t(dim);
    float max_s = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < n_src; ++s) {
      const float* kv = normed.data() + size_t(s) * size_t(dim);
      float dot = 0.0f;
      for (int i = 0; i < dim; ++i) dot += qv[i] * kv[i];
      scores[size_t(s)] = dot * scale;
      max_s = std::max(max_s, scores[size_t(s)]);
    }
    float sum_e = 0.0f;
    for (int s = 0; s < n_src; ++s) {
      scores[size_t(s)] = std::exp(scores[size_t(s)] - max_s);
      sum_e += scores[size_t(s)];
    }
    float* dst = out + size_t(q) * size_t(dim);
    std::fill_n(dst, size_t(dim), 0.0f);
    for (int s = 0; s < n_src; ++s) {
      const float p = scores[size_t(s)] / sum_e;
      const float* vv = normed.data() + size_t(s) * size_t(dim);
      for (int i = 0; i < dim; ++i) dst[i] += p * vv[i];
    }
  }
}

inline void ApplyMessageGate(const float* h, const float* msg, const MessageGateWeights& mg, int dim, int rank,
                             float eps, float* out) {
  const size_t dim_u = static_cast<size_t>(dim);
  std::vector<float> cat(2 * dim_u);
  RmsNorm(h, nullptr, dim, eps, cat.data());
  RmsNorm(msg, nullptr, dim, eps, cat.data() + dim);
  std::vector<float> z(static_cast<size_t>(rank));
  Linear(cat.data(), mg.down.data(), rank, 2 * dim, z.data());
  std::vector<float> fg(dim_u), gm(dim_u);
  Linear(z.data(), mg.forget.data(), dim, rank, fg.data());
  Linear(z.data(), mg.gain.data(), dim, rank, gm.data());
  for (int i = 0; i < dim; ++i) {
    out[i] = (1.0f - std::tanh(fg[size_t(i)])) * h[i] + std::tanh(gm[size_t(i)]) * msg[i];
  }
}

// Static causal depthwise conv: F.conv1d weight[c, k-1-lag] multiplies token `lag` steps back.
inline void StaticShortConvStep(const float* x, const float* w, int ch, int k, ConvRing& ring, float* out) {
  const float inv_norm = 1.0f / std::sqrt(float(k + 1));
  for (int c = 0; c < ch; ++c) {
    const float* wc = w + size_t(c) * size_t(k);
    float acc = x[c] * wc[k - 1];
    for (int lag = 1; lag < k; ++lag) acc += ring.AtLag(lag)[c] * wc[k - 1 - lag];
    out[c] = (acc + x[c]) * inv_norm;
  }
  ring.Push(x);
}

// Dynamic causal conv (full-attn K/V): static_w[lag, c] + dyn_w[head, lag] multiplies token `lag` steps back.
inline void DynamicShortConvStep(const float* x, const float* dyn_in, const float* static_w, const float* weight_proj,
                                 int heads, int head_dim, int hidden, int k, ConvRing& ring, float* out) {
  std::vector<float> dyn(size_t(heads * k));
  Linear(dyn_in, weight_proj, heads * k, hidden, dyn.data());
  const int ch = heads * head_dim;
  const float inv_norm = 1.0f / std::sqrt(float(2 * k + 1));
  for (int h = 0; h < heads; ++h) {
    for (int d = 0; d < head_dim; ++d) {
      const int c = h * head_dim + d;
      float acc = x[c] * (static_w[c] + dyn[size_t(h * k)]);
      for (int lag = 1; lag < k; ++lag) {
        const float tap = static_w[size_t(lag) * size_t(ch) + size_t(c)] + dyn[size_t(h * k + lag)];
        acc += ring.AtLag(lag)[c] * tap;
      }
      out[c] = (acc + x[c]) * inv_norm;
    }
  }
  ring.Push(x);
}

inline void RunAttentionStep(const Inkling2Geometry& g, const LayerWeights& lw, int pos, int slot,
                             const float* q_in, const float* k_in, const float* v_in, Inkling2State& st,
                             bool bf16_act, float* out, const crucible::HostFamilyAblation* abl = nullptr,
                             int phys = 0, int app = 0) {
  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const int r_dim = g.q_heads * g.d_rel;
  const float tau = lw.is_full ? LogScaleTau(pos, g.log_scale_n_floor, g.log_scale_alpha) : 1.0f;

  const size_t q_dim_u = static_cast<size_t>(q_dim);
  const size_t kv_dim_u = static_cast<size_t>(kv_dim);
  const size_t r_dim_u = static_cast<size_t>(r_dim);
  std::vector<float> q(q_dim_u), k_lin(kv_dim_u), v_lin(kv_dim_u);
  std::vector<float> k_conv(kv_dim_u), v_conv(kv_dim_u);
  Linear(q_in, lw.wq.data(), q_dim, g.hidden, q.data());
  L2ClipHeads(q.data(), lw.q_clip_s.data(), g.q_heads, g.head_dim, g.qk_l2_clip, tau);

  Linear(k_in, lw.wk.data(), kv_dim, g.hidden, k_lin.data());
  Linear(v_in, lw.wv.data(), kv_dim, g.hidden, v_lin.data());
  if (lw.is_full) {
    DynamicShortConvStep(k_lin.data(), k_in, lw.k_sconv_w.data(), lw.k_sconv_dyn.data(), g.kv_heads, g.head_dim,
                         g.hidden, g.sconv_kernel, st.conv_k[size_t(slot)], k_conv.data());
    DynamicShortConvStep(v_lin.data(), v_in, lw.v_sconv_w.data(), lw.v_sconv_dyn.data(), g.kv_heads, g.head_dim,
                         g.hidden, g.sconv_kernel, st.conv_v[size_t(slot)], v_conv.data());
  } else {
    StaticShortConvStep(k_lin.data(), lw.k_sconv_w.data(), kv_dim, g.sconv_kernel, st.conv_k[size_t(slot)],
                        k_conv.data());
    StaticShortConvStep(v_lin.data(), lw.v_sconv_w.data(), kv_dim, g.sconv_kernel, st.conv_v[size_t(slot)],
                        v_conv.data());
  }
  L2ClipHeads(k_conv.data(), nullptr, g.kv_heads, g.head_dim, g.qk_l2_clip, 1.0f);
  for (int h = 0; h < g.kv_heads; ++h) {
    float* vh = v_conv.data() + size_t(h * g.head_dim);
    RmsNorm(vh, nullptr, g.head_dim, g.rms_norm_eps, vh);
  }
  MaybeRoundBf16(q, bf16_act);
  MaybeRoundBf16(k_conv, bf16_act);
  MaybeRoundBf16(v_conv, bf16_act);
  st.kv[size_t(slot)].Write(pos, k_conv.data(), v_conv.data());

  std::vector<float> rel(r_dim_u), sinks(static_cast<size_t>(g.q_heads));
  Linear(q_in, lw.wr.data(), r_dim, g.hidden, rel.data());
  L2ClipHeads(rel.data(), lw.rel_clip_s.data(), g.q_heads, g.d_rel, g.rel_l2_clip, tau);
  Linear(q_in, lw.sink_proj.data(), g.q_heads, g.hidden, sinks.data());

  const int k_start = lw.is_full ? 0 : std::max(0, pos - g.sliding_window + 1);
  const int n_keys = pos - k_start + 1;
  const int gqa = g.q_heads / g.kv_heads;
  const float inv_sqrt_hd = 1.0f / std::sqrt(float(g.head_dim));
  std::vector<float> attn_concat(q_dim_u, 0.0f);
  std::vector<float> logits(static_cast<size_t>(n_keys + 1));

  for (int h = 0; h < g.q_heads; ++h) {
    const int kvh = h / gqa;
    const float* qh = q.data() + size_t(h * g.head_dim);
    const float* rh = rel.data() + size_t(h * g.d_rel);
    float max_l = sinks[size_t(h)];
    for (int j = 0; j < n_keys; ++j) {
      const int pk = k_start + j;
      const float* kh = st.kv[size_t(slot)].KeyAt(pk) + size_t(kvh * g.head_dim);
      float sc = 0.0f;
      for (int d = 0; d < g.head_dim; ++d) sc += qh[d] * kh[d];
      sc *= inv_sqrt_hd;
      const int dist = pos - pk;
      const int rel_ext = lw.is_full ? g.rel_extent : g.sliding_window;
      if (dist >= 0 && dist < rel_ext) {
        float rb = 0.0f;
        for (int r = 0; r < g.d_rel; ++r) rb += rh[r] * lw.rel_proj[size_t(r * rel_ext + dist)];
        sc += rb;
      }
      logits[size_t(j)] = sc;
      max_l = std::max(max_l, sc);
    }
    logits[size_t(n_keys)] = sinks[size_t(h)];
    float sum_e = 0.0f;
    for (int j = 0; j <= n_keys; ++j) {
      logits[size_t(j)] = std::exp(logits[size_t(j)] - max_l);
      sum_e += logits[size_t(j)];
    }
    float* oh = attn_concat.data() + size_t(h * g.head_dim);
    for (int j = 0; j < n_keys; ++j) {
      const float prob = logits[size_t(j)] / sum_e;
      const float* vh = st.kv[size_t(slot)].ValAt(k_start + j) + size_t(kvh * g.head_dim);
      for (int d = 0; d < g.head_dim; ++d) oh[d] += prob * vh[d];
    }
  }

  std::vector<float> gate(q_dim_u);
  Linear(q_in, lw.gate_attn.data(), q_dim, g.hidden, gate.data());
  for (int i = 0; i < q_dim; ++i) attn_concat[size_t(i)] *= Sigmoid(gate[size_t(i)]);
  MaybeRoundBf16(attn_concat, bf16_act);
  std::vector<float> o_lin(static_cast<size_t>(g.hidden));
  Linear(attn_concat.data(), lw.wo.data(), g.hidden, q_dim, o_lin.data());
  if (abl) abl->ApplyAttn(phys, app, o_lin.data());
  StaticShortConvStep(o_lin.data(), lw.post_attn_conv.data(), g.hidden, g.sconv_kernel, st.conv_attn[size_t(slot)], out);
  if (abl) abl->ApplyPostAttn(phys, app, out);
}

inline void RunMoeStep(const Inkling2Geometry& g, const LayerWeights& lw, int slot, const float* x,
                       Inkling2State& st, bool bf16_act, float* out, const crucible::HostFamilyAblation* abl = nullptr,
                       int phys = 0, int app = 0) {
  std::vector<float> router_logits(size_t(g.n_experts));
  Linear(x, lw.router_w.data(), g.n_experts, g.hidden, router_logits.data());
  std::vector<float> scores(size_t(g.n_experts));
  std::vector<int> idx(size_t(g.n_experts));
  for (int e = 0; e < g.n_experts; ++e) {
    scores[size_t(e)] = Sigmoid(router_logits[size_t(e)]);
    idx[size_t(e)] = e;
  }
  const int denom_k = g.moe_alpha_norm ? g.NativeTopK() : g.top_k;
  const int sel_k = std::max(g.top_k, denom_k);
  std::partial_sort(idx.begin(), idx.begin() + sel_k, idx.end(), [&](int a, int b) {
    const float sa = scores[size_t(a)] + lw.router_bias[size_t(a)];
    const float sb = scores[size_t(b)] + lw.router_bias[size_t(b)];
    return sa != sb ? (sa > sb) : (a < b);
  });
  float w_sum = 0.0f;
  for (int k = 0; k < denom_k; ++k) w_sum += scores[size_t(idx[size_t(k)])];
  const float inv_sum = g.route_scale / (w_sum + 1e-20f);

  std::vector<float> accum(size_t(g.hidden), 0.0f);
  std::vector<float> gu(size_t(2 * g.moe_inter)), act(size_t(g.moe_inter)), e_out(size_t(g.hidden));
  const size_t gu_stride = size_t(2 * g.moe_inter) * size_t(g.hidden);
  const size_t dn_stride = size_t(g.hidden) * size_t(g.moe_inter);
  for (int k = 0; k < g.top_k; ++k) {
    const int e = idx[size_t(k)];
    const float rw = scores[size_t(e)] * inv_sum;
    Linear(x, lw.gate_up.data() + size_t(e) * gu_stride, 2 * g.moe_inter, g.hidden, gu.data());
    for (int i = 0; i < g.moe_inter; ++i) {
      const float gv = gu[size_t(i)];
      const float uv = gu[size_t(g.moe_inter + i)];
      act[size_t(i)] = Softcap(gv, g.mlp_gate_softcap) * Sigmoid(gv) * Softcap(uv, g.mlp_up_softcap);
    }
    MaybeRoundBf16(act, bf16_act);
    Linear(act.data(), lw.down.data() + size_t(e) * dn_stride, g.hidden, g.moe_inter, e_out.data());
    for (int i = 0; i < g.hidden; ++i) accum[size_t(i)] += rw * e_out[size_t(i)];
  }
  MaybeRoundBf16(accum, bf16_act);
  if (abl) abl->ApplyMlp(phys, app, accum.data());
  StaticShortConvStep(accum.data(), lw.post_mlp_conv.data(), g.hidden, g.sconv_kernel, st.conv_mlp[size_t(slot)], out);
  if (abl) abl->ApplyPostMlp(phys, app, out);
}

inline std::vector<float> RunLayerApplication(const Inkling2Weights& w, const Inkling2Geometry& g,
                                              const AppStep& step, int pos,
                                              const std::vector<float>& h_in,
                                              std::vector<std::vector<float>>& blocks,
                                              const std::vector<float>* msgs, Inkling2State& st, bool bf16_act,
                                              const crucible::HostFamilyAblation* abl = nullptr) {
  const auto& lw = w.layers[size_t(step.phys)];
  const int D = g.hidden;
  const std::vector<float> block_residual = h_in;

  std::vector<const float*> srcs;
  srcs.reserve(blocks.size() + 1);
  for (const auto& b : blocks) srcs.push_back(b.data());
  srcs.push_back(h_in.data());

  const size_t du = static_cast<size_t>(D);
  std::vector<float> q_in(du), k_in(du), v_in(du);
  if (lw.is_full) {
    std::vector<float> hq, hk, hv;
    if (step.phys == 0) {
      hq = h_in;
      hk = h_in;
      hv = h_in;
    } else {
      std::vector<float> qkv(3 * du);
      AttnResMix(srcs, lw.attn_query.data(), 3, D, g.rms_norm_eps, qkv.data());
      hq.assign(qkv.begin(), qkv.begin() + D);
      hk.assign(qkv.begin() + D, qkv.begin() + 2 * D);
      hv.assign(qkv.begin() + 2 * D, qkv.end());
    }
    if (msgs) {
      ApplyMessageGate(hq.data(), msgs->data() + 0 * D, lw.ctrl_q, D, g.loop_gate_rank, g.rms_norm_eps, hq.data());
      ApplyMessageGate(hk.data(), msgs->data() + 1 * D, lw.ctrl_k, D, g.loop_gate_rank, g.rms_norm_eps, hk.data());
      ApplyMessageGate(hv.data(), msgs->data() + 2 * D, lw.ctrl_v, D, g.loop_gate_rank, g.rms_norm_eps, hv.data());
    }
    RmsNorm(hq.data(), lw.q_input_norm.data(), D, g.rms_norm_eps, q_in.data());
    RmsNorm(hk.data(), lw.k_input_norm.data(), D, g.rms_norm_eps, k_in.data());
    RmsNorm(hv.data(), lw.v_input_norm.data(), D, g.rms_norm_eps, v_in.data());
  } else {
    std::vector<float> ha = h_in;
    if (step.phys > 0) AttnResMix(srcs, lw.attn_query.data(), 1, D, g.rms_norm_eps, ha.data());
    if (msgs) {
      std::vector<float> gq(du), gk(du), gv(du);
      ApplyMessageGate(ha.data(), msgs->data() + 0 * D, lw.ctrl_q, D, g.loop_gate_rank, g.rms_norm_eps, gq.data());
      ApplyMessageGate(ha.data(), msgs->data() + 1 * D, lw.ctrl_k, D, g.loop_gate_rank, g.rms_norm_eps, gk.data());
      ApplyMessageGate(ha.data(), msgs->data() + 2 * D, lw.ctrl_v, D, g.loop_gate_rank, g.rms_norm_eps, gv.data());
      RmsNorm(gq.data(), lw.input_norm.data(), D, g.rms_norm_eps, q_in.data());
      RmsNorm(gk.data(), lw.input_norm.data(), D, g.rms_norm_eps, k_in.data());
      RmsNorm(gv.data(), lw.input_norm.data(), D, g.rms_norm_eps, v_in.data());
    } else {
      RmsNorm(ha.data(), lw.input_norm.data(), D, g.rms_norm_eps, q_in.data());
      k_in = q_in;
      v_in = q_in;
    }
  }
  MaybeRoundBf16(q_in, bf16_act);
  MaybeRoundBf16(k_in, bf16_act);
  MaybeRoundBf16(v_in, bf16_act);

  std::vector<float> attn_out(du);
  RunAttentionStep(g, lw, pos, step.cache_slot, q_in.data(), k_in.data(), v_in.data(), st, bf16_act, attn_out.data(),
                   abl, step.phys, step.app);

  std::vector<float> residual = attn_out;
  if (step.is_boundary) {
    blocks.push_back(block_residual);
  } else {
    for (int i = 0; i < D; ++i) residual[size_t(i)] += block_residual[size_t(i)];
  }

  std::vector<const float*> mlp_srcs;
  mlp_srcs.reserve(blocks.size() + 1);
  for (const auto& b : blocks) mlp_srcs.push_back(b.data());
  mlp_srcs.push_back(residual.data());
  std::vector<float> h_mlp(du);
  AttnResMix(mlp_srcs, lw.mlp_query.data(), 1, D, g.rms_norm_eps, h_mlp.data());
  if (msgs) {
    ApplyMessageGate(h_mlp.data(), msgs->data() + 3 * D, lw.ctrl_mlp, D, g.loop_gate_rank, g.rms_norm_eps,
                     h_mlp.data());
  }
  std::vector<float> mlp_normed(du);
  RmsNorm(h_mlp.data(), lw.mlp_norm.data(), D, g.rms_norm_eps, mlp_normed.data());
  MaybeRoundBf16(mlp_normed, bf16_act);

  std::vector<float> mlp_out(du);
  RunMoeStep(g, lw, step.cache_slot, mlp_normed.data(), st, bf16_act, mlp_out.data(), abl, step.phys, step.app);

  std::vector<float> h_out(du);
  for (int i = 0; i < D; ++i) h_out[size_t(i)] = residual[size_t(i)] + mlp_out[size_t(i)];
  MaybeRoundBf16(h_out, bf16_act);
  return h_out;
}

}  // namespace ops

// Runs tokens sequentially through the full looped trunk using `state` (creating a fresh one if null).
// Returns flattened logits [tokens.size(), unpadded_vocab] after final_logit_softcapping.
// Optional `on_app` callback receives (app_idx, [tokens.size() * D]) after each logical application finishes.
inline std::vector<float> ForwardTokens(
    const Inkling2Weights& w, const std::vector<int>& tokens, Inkling2State* state = nullptr,
    bool bf16_act_rounding = false,
    const std::function<void(int, const std::vector<float>&)>& on_app = nullptr,
    const crucible::HostFamilyAblation* abl = nullptr) {
  if (!w.geom.IsValid()) throw std::invalid_argument("inkling2: invalid weights geometry");
  if (state && !(state->geom == w.geom)) throw std::invalid_argument("inkling2: state geometry mismatch");
  const auto g = state ? w.geom.WithRoute(state->route) : w.geom;
  const int T = int(tokens.size());
  for (int tok : tokens) {
    if (tok < 0 || tok >= g.vocab) throw std::out_of_range("inkling2: token_id out of vocab");
  }
  std::optional<Inkling2State> local_state;
  if (!state) local_state.emplace(g, std::max(1, T));
  Inkling2State& st = state ? *state : *local_state;
  if (st.pos < 0 || st.pos + T > st.max_ctx) {
    throw std::out_of_range("inkling2: sequence exceeds state max_ctx");
  }
  const int D = g.hidden;
  const auto sched = g.BuildSchedule();

  std::vector<std::vector<float>> app_bufs;
  if (on_app) app_bufs.assign(sched.size(), std::vector<float>(size_t(T * D), 0.0f));

  std::vector<float> all_logits(size_t(T) * size_t(g.unpadded_vocab), 0.0f);
  for (int t = 0; t < T; ++t) {
    const int tok = tokens[size_t(t)];
    if (tok < 0 || tok >= g.vocab) throw std::out_of_range("inkling2: token_id out of vocab");
    const int pos = st.pos++;

    const size_t du = static_cast<size_t>(D);
    std::vector<float> h(du);
    ApplyEmbedNormF32(w.embed.data() + size_t(tok) * du, w.embed_norm.data(), D, g.rms_norm_eps, h.data());
    ops::MaybeRoundBf16(h, bf16_act_rounding);

    std::vector<std::vector<float>> blocks, pre_blocks, prev_blocks;
    std::vector<float> pre_h, prev_h;
    size_t npre = 0;

    for (const AppStep& step : sched) {
      if (step.phys == g.loop_start && step.pass == 0) {
        pre_h = h;
        pre_blocks = blocks;
        npre = pre_blocks.size();
      } else if (step.is_restart) {
        prev_blocks.assign(blocks.begin() + ptrdiff_t(npre + 1), blocks.end());
        prev_h = h;
        h = pre_h;
        blocks = pre_blocks;
      }

      std::vector<float> msg_buf;
      const std::vector<float>* msg_ptr = nullptr;
      if (step.has_msg) {
        std::vector<const float*> msrcs;
        msrcs.reserve(prev_blocks.size() + 1);
        for (const auto& pb : prev_blocks) msrcs.push_back(pb.data());
        msrcs.push_back(prev_h.data());
        msg_buf.resize(4 * du);
        ops::AttnResMix(msrcs, w.message_query.data() + size_t(step.loop_idx) * 4 * du, 4, D, g.rms_norm_eps,
                        msg_buf.data());
        msg_ptr = &msg_buf;
      }

      h = ops::RunLayerApplication(w, g, step, pos, h, blocks, msg_ptr, st, bf16_act_rounding, abl);
      if (on_app) std::copy_n(h.data(), du, app_bufs[size_t(step.app)].data() + size_t(t) * du);
    }

    std::vector<const float*> fsrcs;
    fsrcs.reserve(blocks.size() + 1);
    for (const auto& b : blocks) fsrcs.push_back(b.data());
    fsrcs.push_back(h.data());
    std::vector<float> h_fin(du), h_norm(du);
    ops::AttnResMix(fsrcs, w.output_query.data(), 1, D, g.rms_norm_eps, h_fin.data());
    ops::RmsNorm(h_fin.data(), w.final_norm.data(), D, g.rms_norm_eps, h_norm.data());
    ops::MaybeRoundBf16(h_norm, bf16_act_rounding);

    float* ldst = all_logits.data() + size_t(t) * size_t(g.unpadded_vocab);
    ops::Linear(h_norm.data(), w.unembed.data(), g.unpadded_vocab, D, ldst);
    for (int v = 0; v < g.unpadded_vocab; ++v) ldst[v] = ops::Softcap(ldst[v], g.final_logit_softcap);
  }

  if (on_app) {
    for (size_t a = 0; a < sched.size(); ++a) on_app(int(a), app_bufs[a]);
  }
  return all_logits;
}

}  // namespace crucible::inkling2
