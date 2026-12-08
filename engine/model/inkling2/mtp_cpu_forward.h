// Exact host C++20 FP32 reference oracle for the Inkling 2 Mini DSpark MTP drafter.
// Implements WarmMtpContext (softmax tap fusion + context K/V cache fill + RNN feature capture)
// and ProposeMtpBlock (3-layer bidirectional GQA + SwiGLU + sequential Markov RNN head).
#pragma once

#include "cpu_forward.h"
#include "mtp_geometry.h"
#include "mtp_pack.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

struct Inkling2MtpState {
  Inkling2MtpGeometry geom;
  int max_ctx = 0;
  int pos = 0;
  std::vector<AppKvCache> kv;
  std::vector<float> f_rnn;  // [hidden], last warmed token's Markov context feature

  Inkling2MtpState(const Inkling2MtpGeometry& g, int max_context) : geom(g), max_ctx(max_context), pos(0) {
    if (!g.IsValid()) throw std::invalid_argument("inkling2 mtp state: invalid geometry");
    if (max_context <= 0 || max_context > g.max_context) {
      throw std::invalid_argument("inkling2 mtp state: max_context out of range");
    }
    const int kv_dim = g.kv_heads * g.head_dim;
    kv.resize(static_cast<size_t>(g.layers));
    for (int l = 0; l < g.layers; ++l) {
      const bool local = g.IsLocalLayer(l);
      const int cap = local ? std::min(max_context, g.sliding_window) : max_context;
      kv[static_cast<size_t>(l)].Init(local, cap, kv_dim);
    }
    f_rnn.assign(static_cast<size_t>(g.hidden), 0.0f);
  }

  void Reset() {
    pos = 0;
    for (auto& slot : kv) slot.Reset();
    std::fill(f_rnn.begin(), f_rnn.end(), 0.0f);
  }
};

struct MtpProposal {
  std::vector<int> draft_tokens;               // [block_size - 1]
  std::vector<std::vector<float>> step_logits; // [block_size - 1][unpadded_vocab]
  std::vector<float> final_rnn_state;          // [markov_rank]
};

namespace mtp_ops {

inline void SoftmaxRow(const float* in, int n, float* out) {
  float max_v = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < n; ++i) max_v = std::max(max_v, in[i]);
  float sum_e = 0.0f;
  for (int i = 0; i < n; ++i) {
    out[i] = std::exp(in[i] - max_v);
    sum_e += out[i];
  }
  const float inv = 1.0f / sum_e;
  for (int i = 0; i < n; ++i) out[i] *= inv;
}

inline void FuseTaps(const float* token_taps, const float* fuse_logits, int num_taps, int hidden, float* out) {
  std::vector<float> probs(static_cast<size_t>(num_taps));
  SoftmaxRow(fuse_logits, num_taps, probs.data());
  std::fill_n(out, static_cast<size_t>(hidden), 0.0f);
  for (int k = 0; k < num_taps; ++k) {
    const float p = probs[static_cast<size_t>(k)];
    const float* tap = token_taps + static_cast<size_t>(k) * static_cast<size_t>(hidden);
    for (int i = 0; i < hidden; ++i) out[i] += p * tap[i];
  }
}

inline void RmsNormHeads(float* x, const float* weight, int heads, int head_dim, float eps) {
  for (int h = 0; h < heads; ++h) {
    float* xh = x + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    ops::RmsNorm(xh, weight, head_dim, eps, xh);
  }
}

// Half-split NeoX RoPE matching DSpark g_dsp_qk_rope: pairs (i, i + head_dim/2).
inline void ApplyNeoXRoPE(float* x, int heads, int head_dim, int pos, float rope_theta) {
  const int half = head_dim / 2;
  const double log_theta = std::log(double(rope_theta));
  for (int i = 0; i < half; ++i) {
    const double inv_freq = std::exp(-double(i) * 2.0 * log_theta / double(head_dim));
    const double angle = double(pos) * inv_freq;
    const float c = float(std::cos(angle));
    const float s = float(std::sin(angle));
    for (int h = 0; h < heads; ++h) {
      float* xh = x + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
      const float x0 = xh[i];
      const float x1 = xh[i + half];
      xh[i] = x0 * c - x1 * s;
      xh[i + half] = x1 * c + x0 * s;
    }
  }
}

}  // namespace mtp_ops

// Validates all weight and state vector sizes and runtime bounds before any pointer indexing.
inline void ValidateMtpWeightsAndState(const Inkling2MtpWeights& w, const Inkling2MtpState& state) {
  const auto& g = w.geom;
  if (!g.IsValid()) throw std::invalid_argument("inkling2 mtp: invalid weights geometry");
  if (!(state.geom == g)) throw std::invalid_argument("inkling2 mtp: state geometry mismatch");
  if (state.max_ctx <= 0 || state.max_ctx > g.max_context) {
    throw std::invalid_argument("inkling2 mtp: state max_ctx out of range");
  }
  if (state.pos < 0 || state.pos > state.max_ctx) {
    throw std::out_of_range("inkling2 mtp: state pos out of range");
  }
  const size_t d = static_cast<size_t>(g.hidden);
  const size_t q_dim = static_cast<size_t>(g.q_heads) * static_cast<size_t>(g.head_dim);
  const size_t kv_dim = static_cast<size_t>(g.kv_heads) * static_cast<size_t>(g.head_dim);
  const size_t inter = static_cast<size_t>(g.intermediate);
  const size_t r = static_cast<size_t>(g.markov_rank);

  if (state.kv.size() != static_cast<size_t>(g.layers) || state.f_rnn.size() != d) {
    throw std::invalid_argument("inkling2 mtp: state buffer sizes mismatch geometry");
  }
  for (int l = 0; l < g.layers; ++l) {
    const auto& slot = state.kv[static_cast<size_t>(l)];
    const bool local = g.IsLocalLayer(l);
    const int min_cap = local ? std::min(state.max_ctx, g.sliding_window) : state.max_ctx;
    if (slot.is_sliding != local || slot.kv_dim != int(kv_dim) || slot.capacity < min_cap) {
      throw std::invalid_argument("inkling2 mtp: state KV slot descriptor mismatch");
    }
    const size_t need = static_cast<size_t>(slot.capacity) * kv_dim;
    if (slot.k.size() != need || slot.v.size() != need) {
      throw std::invalid_argument("inkling2 mtp: state KV buffer size mismatch");
    }
  }

  if (w.fuse_weight.size() != static_cast<size_t>(g.layers + 1) * static_cast<size_t>(g.num_taps) ||
      w.mask_embed.size() != d || w.final_norm.size() != d || w.markov_dflare_norm.size() != d ||
      w.markov_w1.size() != static_cast<size_t>(g.vocab) * r ||
      w.rnn_proj_w.size() != static_cast<size_t>(g.RnnProjOutDim()) * static_cast<size_t>(g.RnnProjInDim()) ||
      w.rnn_proj_b.size() != static_cast<size_t>(g.RnnProjOutDim()) || w.hidden_out_w.size() != d * r ||
      w.hidden_out_b.size() != d || w.layers.size() != static_cast<size_t>(g.layers)) {
    throw std::invalid_argument("inkling2 mtp: weight buffer sizes mismatch geometry");
  }
  for (int l = 0; l < g.layers; ++l) {
    const auto& lw = w.layers[static_cast<size_t>(l)];
    if (lw.input_layernorm.size() != d || lw.dflare_norm.size() != d || lw.post_attention_layernorm.size() != d ||
        lw.q_norm.size() != static_cast<size_t>(g.head_dim) || lw.k_norm.size() != static_cast<size_t>(g.head_dim) ||
        lw.k_norm_ctx.size() != static_cast<size_t>(g.head_dim) || lw.q_proj.size() != q_dim * d ||
        lw.k_proj.size() != kv_dim * d || lw.v_proj.size() != kv_dim * d || lw.o_proj.size() != d * q_dim ||
        lw.k_proj_ctx.size() != kv_dim * d || lw.v_proj_ctx.size() != kv_dim * d || lw.gate_proj.size() != inter * d ||
        lw.up_proj.size() != inter * d || lw.down_proj.size() != d * inter) {
      throw std::invalid_argument("inkling2 mtp: layer weight buffer sizes mismatch geometry");
    }
  }
}

// Warms MTP context KV caches and Markov RNN feature from target taps [n_tokens, num_taps, hidden].
inline void WarmMtpContext(const Inkling2MtpWeights& w, const float* target_taps, int n_tokens,
                           Inkling2MtpState* state) {
  if (!state) throw std::invalid_argument("inkling2 mtp: null state pointer");
  ValidateMtpWeightsAndState(w, *state);
  const auto& g = w.geom;
  if (n_tokens < 0) throw std::invalid_argument("inkling2 mtp: negative token count");
  if (n_tokens == 0) return;
  if (!target_taps) throw std::invalid_argument("inkling2 mtp: null target_taps pointer");
  if (n_tokens > state->max_ctx - state->pos) {
    throw std::out_of_range("inkling2 mtp: WarmMtpContext exceeds state max_ctx");
  }

  const int d = g.hidden;
  const int kv_dim = g.kv_heads * g.head_dim;
  const size_t du = static_cast<size_t>(d);
  const size_t kvu = static_cast<size_t>(kv_dim);
  const size_t tap_stride = static_cast<size_t>(g.num_taps) * du;

  std::vector<float> mix(du);
  std::vector<float> c(du);
  std::vector<float> k_ctx(kvu);
  std::vector<float> v_ctx(kvu);

  for (int t = 0; t < n_tokens; ++t) {
    const int pos = state->pos + t;
    const float* tok_taps = target_taps + static_cast<size_t>(t) * tap_stride;
    for (int l = 0; l < g.layers; ++l) {
      const auto& lw = w.layers[static_cast<size_t>(l)];
      mtp_ops::FuseTaps(tok_taps, w.fuse_weight.data() + static_cast<size_t>(l) * static_cast<size_t>(g.num_taps),
                        g.num_taps, d, mix.data());
      ops::RmsNorm(mix.data(), lw.dflare_norm.data(), d, g.rms_norm_eps, c.data());
      ops::Linear(c.data(), lw.k_proj_ctx.data(), kv_dim, d, k_ctx.data());
      mtp_ops::RmsNormHeads(k_ctx.data(), lw.k_norm_ctx.data(), g.kv_heads, g.head_dim, g.rms_norm_eps);
      mtp_ops::ApplyNeoXRoPE(k_ctx.data(), g.kv_heads, g.head_dim, pos, g.rope_theta);
      ops::Linear(c.data(), lw.v_proj_ctx.data(), kv_dim, d, v_ctx.data());
      state->kv[static_cast<size_t>(l)].Write(pos, k_ctx.data(), v_ctx.data());
    }
    if (t == n_tokens - 1) {
      mtp_ops::FuseTaps(tok_taps,
                        w.fuse_weight.data() + static_cast<size_t>(g.layers) * static_cast<size_t>(g.num_taps),
                        g.num_taps, d, mix.data());
      ops::RmsNorm(mix.data(), w.markov_dflare_norm.data(), d, g.rms_norm_eps, state->f_rnn.data());
    }
  }
  state->pos += n_tokens;
}

// Proposes `block_size - 1` draft tokens starting from `anchor_token_id` at `state.pos` without mutating `state`.
inline MtpProposal ProposeMtpBlock(
    const Inkling2MtpWeights& w, const Inkling2MtpState& state, int anchor_token_id,
    const std::function<std::vector<float>(int)>& embed_fn,
    const std::function<std::vector<float>(const std::vector<float>&)>& unembed_fn) {
  ValidateMtpWeightsAndState(w, state);
  const auto& g = w.geom;
  if (anchor_token_id < 0 || anchor_token_id >= g.vocab) {
    throw std::out_of_range("inkling2 mtp: anchor_token_id out of vocab");
  }
  if (!embed_fn || !unembed_fn) throw std::invalid_argument("inkling2 mtp: embed/unembed callbacks required");
  if (g.block_size > state.max_ctx - state.pos) {
    throw std::out_of_range("inkling2 mtp: draft block exceeds state max_ctx");
  }

  const int b = g.block_size;
  const int d = g.hidden;
  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const size_t bu = static_cast<size_t>(b);
  const size_t du = static_cast<size_t>(d);
  const size_t qdu = static_cast<size_t>(q_dim);
  const size_t kvdu = static_cast<size_t>(kv_dim);
  const size_t interu = static_cast<size_t>(g.intermediate);
  const int gqa = g.q_heads / g.kv_heads;
  const float inv_sqrt_hd = 1.0f / std::sqrt(float(g.head_dim));
  const int anchor_pos = state.pos;

  // Step 1: initial draft block [anchor_embed, mask_embed, ..., mask_embed].
  std::vector<std::vector<float>> x(bu);
  x[0] = embed_fn(anchor_token_id);
  if (x[0].size() != du) throw std::runtime_error("inkling2 mtp: embed_fn returned wrong hidden size");
  for (int j = 1; j < b; ++j) x[static_cast<size_t>(j)] = w.mask_embed;

  // Step 2: 3 bidirectional GQA + SwiGLU transformer layers attending over warmed context + self-block.
  std::vector<float> h(du);
  std::vector<std::vector<float>> q(bu, std::vector<float>(qdu));
  std::vector<std::vector<float>> k_self(bu, std::vector<float>(kvdu));
  std::vector<std::vector<float>> v_self(bu, std::vector<float>(kvdu));
  std::vector<float> attn_out(qdu);
  std::vector<float> o_proj_out(du);
  std::vector<float> gate(interu);
  std::vector<float> up(interu);
  std::vector<float> act(interu);
  std::vector<float> down(du);

  for (int l = 0; l < g.layers; ++l) {
    const auto& lw = w.layers[static_cast<size_t>(l)];
    for (int j = 0; j < b; ++j) {
      const size_t ju = static_cast<size_t>(j);
      ops::RmsNorm(x[ju].data(), lw.input_layernorm.data(), d, g.rms_norm_eps, h.data());
      ops::Linear(h.data(), lw.q_proj.data(), q_dim, d, q[ju].data());
      mtp_ops::RmsNormHeads(q[ju].data(), lw.q_norm.data(), g.q_heads, g.head_dim, g.rms_norm_eps);
      mtp_ops::ApplyNeoXRoPE(q[ju].data(), g.q_heads, g.head_dim, anchor_pos + j, g.rope_theta);

      ops::Linear(h.data(), lw.k_proj.data(), kv_dim, d, k_self[ju].data());
      mtp_ops::RmsNormHeads(k_self[ju].data(), lw.k_norm.data(), g.kv_heads, g.head_dim, g.rms_norm_eps);
      mtp_ops::ApplyNeoXRoPE(k_self[ju].data(), g.kv_heads, g.head_dim, anchor_pos + j, g.rope_theta);

      ops::Linear(h.data(), lw.v_proj.data(), kv_dim, d, v_self[ju].data());
    }

    // R2-L3 contract: local layers keep a fixed sliding_window context KV ring holding
    // [max(0, anchor_pos - sliding_window), anchor_pos - 1]; all block queries attend bidirectionally
    // over [context_ring, self_block] (matching gpu_mtp_kernels.h).
    const int ctx_start = g.IsLocalLayer(l) ? std::max(0, anchor_pos - g.sliding_window) : 0;
    const int ctx_len = anchor_pos - ctx_start;
    const int total_keys = ctx_len + b;
    std::vector<float> scores(static_cast<size_t>(total_keys));

    std::vector<std::vector<float>> next_x = x;
    for (int j = 0; j < b; ++j) {
      const size_t ju = static_cast<size_t>(j);
      std::fill(attn_out.begin(), attn_out.end(), 0.0f);
      for (int qh_idx = 0; qh_idx < g.q_heads; ++qh_idx) {
        const int kvh_idx = qh_idx / gqa;
        const float* qh = q[ju].data() + static_cast<size_t>(qh_idx * g.head_dim);
        float max_s = -std::numeric_limits<float>::infinity();
        for (int ki = 0; ki < total_keys; ++ki) {
          const float* kh = (ki < ctx_len)
                                ? (state.kv[static_cast<size_t>(l)].KeyAt(ctx_start + ki) +
                                   static_cast<size_t>(kvh_idx * g.head_dim))
                                : (k_self[static_cast<size_t>(ki - ctx_len)].data() +
                                   static_cast<size_t>(kvh_idx * g.head_dim));
          float dot = 0.0f;
          for (int dim = 0; dim < g.head_dim; ++dim) dot += qh[dim] * kh[dim];
          const float sc = dot * inv_sqrt_hd;
          scores[static_cast<size_t>(ki)] = sc;
          max_s = std::max(max_s, sc);
        }
        float sum_e = 0.0f;
        for (int ki = 0; ki < total_keys; ++ki) {
          scores[static_cast<size_t>(ki)] = std::exp(scores[static_cast<size_t>(ki)] - max_s);
          sum_e += scores[static_cast<size_t>(ki)];
        }
        float* oh = attn_out.data() + static_cast<size_t>(qh_idx * g.head_dim);
        for (int ki = 0; ki < total_keys; ++ki) {
          const float prob = scores[static_cast<size_t>(ki)] / sum_e;
          const float* vh = (ki < ctx_len)
                                ? (state.kv[static_cast<size_t>(l)].ValAt(ctx_start + ki) +
                                   static_cast<size_t>(kvh_idx * g.head_dim))
                                : (v_self[static_cast<size_t>(ki - ctx_len)].data() +
                                   static_cast<size_t>(kvh_idx * g.head_dim));
          for (int dim = 0; dim < g.head_dim; ++dim) oh[dim] += prob * vh[dim];
        }
      }
      ops::Linear(attn_out.data(), lw.o_proj.data(), d, q_dim, o_proj_out.data());
      for (int i = 0; i < d; ++i) next_x[ju][static_cast<size_t>(i)] += o_proj_out[static_cast<size_t>(i)];

      ops::RmsNorm(next_x[ju].data(), lw.post_attention_layernorm.data(), d, g.rms_norm_eps, h.data());
      ops::Linear(h.data(), lw.gate_proj.data(), g.intermediate, d, gate.data());
      ops::Linear(h.data(), lw.up_proj.data(), g.intermediate, d, up.data());
      for (int i = 0; i < g.intermediate; ++i) {
        const float gv = gate[static_cast<size_t>(i)];
        act[static_cast<size_t>(i)] = (gv * ops::Sigmoid(gv)) * up[static_cast<size_t>(i)];
      }
      ops::Linear(act.data(), lw.down_proj.data(), d, g.intermediate, down.data());
      for (int i = 0; i < d; ++i) next_x[ju][static_cast<size_t>(i)] += down[static_cast<size_t>(i)];
    }
    x = std::move(next_x);
  }

  // Step 3: final norm over draft positions.
  std::vector<std::vector<float>> h_blk(bu, std::vector<float>(du));
  for (int j = 0; j < b; ++j) {
    const size_t ju = static_cast<size_t>(j);
    ops::RmsNorm(x[ju].data(), w.final_norm.data(), d, g.rms_norm_eps, h_blk[ju].data());
  }

  // Step 4: sequential Markov RNN head producing `block_size - 1` draft tokens.
  const int r = g.markov_rank;
  const size_t ru = static_cast<size_t>(r);
  std::vector<float> rnn_state(ru, 0.0f);
  std::vector<float> rnn_in(static_cast<size_t>(g.RnnProjInDim()));
  std::vector<float> joint(static_cast<size_t>(g.RnnProjOutDim()));
  std::vector<float> latent(ru);
  std::vector<float> h_delta(du);
  std::vector<float> h_eff(du);

  MtpProposal out;
  out.draft_tokens.reserve(static_cast<size_t>(b - 1));
  out.step_logits.reserve(static_cast<size_t>(b - 1));

  int prev_tok = anchor_token_id;
  for (int step = 1; step < b; ++step) {
    if (prev_tok < 0 || prev_tok >= g.vocab) {
      throw std::out_of_range("inkling2 mtp: predicted token_id out of vocab");
    }
    const float* w1_row = w.markov_w1.data() + static_cast<size_t>(prev_tok) * ru;
    std::copy_n(rnn_state.data(), ru, rnn_in.data());
    std::copy_n(w1_row, ru, rnn_in.data() + ru);
    std::copy_n(h_blk[static_cast<size_t>(step)].data(), du, rnn_in.data() + 2 * ru);
    std::copy_n(state.f_rnn.data(), du, rnn_in.data() + 2 * ru + du);

    ops::Linear(rnn_in.data(), w.rnn_proj_w.data(), g.RnnProjOutDim(), g.RnnProjInDim(), joint.data());
    for (int i = 0; i < g.RnnProjOutDim(); ++i) joint[static_cast<size_t>(i)] += w.rnn_proj_b[static_cast<size_t>(i)];

    for (int i = 0; i < r; ++i) {
      const size_t iu = static_cast<size_t>(i);
      const float g_val = ops::Sigmoid(joint[iu]);
      const float cand = std::tanh(joint[ru + iu]);
      latent[iu] = std::tanh(joint[2 * ru + iu]);
      rnn_state[iu] = g_val * rnn_state[iu] + (1.0f - g_val) * cand;
    }

    ops::Linear(latent.data(), w.hidden_out_w.data(), d, r, h_delta.data());
    for (int i = 0; i < d; ++i) {
      const size_t iu = static_cast<size_t>(i);
      h_eff[iu] = h_blk[static_cast<size_t>(step)][iu] + h_delta[iu] + w.hidden_out_b[iu];
    }

    std::vector<float> logits = unembed_fn(h_eff);
    if (logits.size() != static_cast<size_t>(g.unpadded_vocab)) {
      throw std::runtime_error("inkling2 mtp: unembed_fn returned wrong vocab size");
    }
    int best_tok = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < g.unpadded_vocab; ++v) {
      if (logits[static_cast<size_t>(v)] > best_val) {
        best_val = logits[static_cast<size_t>(v)];
        best_tok = v;
      }
    }
    prev_tok = best_tok;
    out.draft_tokens.push_back(best_tok);
    out.step_logits.push_back(std::move(logits));
  }
  out.final_rnn_state = std::move(rnn_state);
  return out;
}

}  // namespace crucible::inkling2
