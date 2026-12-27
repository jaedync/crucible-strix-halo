// SPDX-License-Identifier: Apache-2.0
// Pure-host exact CPU reference forward pass for Meta Muse-Glimmer-1.5-30B.
// Matches Hugging Face transformers modeling_muse_glimmer.py (MuseGlimmerForConditionalGeneration):
//   - Weightless RMSNorm on embed_tokens (eps = rms_norm_eps) for target input; raw embed_tokens for DFlash2.
//   - Four centered RMSNorms per layer: (1 + w) with rms_norm_eps on pre-norms, post_norm_eps on post-norms.
//   - Weightless QK RMSNorm (eps = rms_norm_eps) + qk_scale_factor on Q; NeoX half-split RoPE on sliding
//     layers (theta = 500000), NoPE on every 4th global full-attention layer.
//   - Output gating: attn_out * sigmoid(self_attn.gate_proj(h_in)) -> o_proj -> post_attention_layernorm -> +res.
//   - SwiGLU MLP: down_proj(silu(gate_proj(h)) * up_proj(h)) -> post_feedforward_layernorm -> +res.
//   - Final non-centered RMSNorm (* w, eps = rms_norm_eps) -> lm_head (valid rows [0, vocab)) ->
//     final_logit_softcap * tanh(logits * output_multiplier / final_logit_softcap).
// Supports both dense FP32/BF16 and EXL3 mul1 (integer K=1..8 and half-integer K=1.5/2.5/3.5) weights,
// optional DFlash2 feature tap capture AFTER target_layer_ids, and rooted verification trees (dflash::TreePaths).
#pragma once

#include "../../exl3/host_exl3.h"
#include "../../runtime/dflash_tree.h"
#include "pack_reader.h"
#include "state.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace crucible::muse_glimmer {

struct CpuTapCapture {
  const int* layer_ids = nullptr;  // sorted layer indices (output AFTER layer l)
  int num_taps = 0;
  float* out = nullptr;            // [rows, num_taps * hidden]
  int capacity = 0;
};

namespace cpu_ops {

inline float RoundBf16(float x) noexcept {
  return crucible::exl3_host::Bf16BitsToF32(crucible::exl3_host::F32ToBf16Bits(x));
}

inline float MaybeBf16(float x, bool bf16_act) noexcept { return bf16_act ? RoundBf16(x) : x; }

inline float Sigmoid(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

inline float Silu(float x) noexcept { return x * Sigmoid(x); }

inline float SoftcapLogit(float raw, float output_multiplier, float cap) noexcept {
  return cap * std::tanh((raw * output_multiplier) / cap);
}

// Weightless RMSNorm: x * rsqrt(mean(x^2) + eps).
inline void WeightlessRmsNorm(const float* x, int n, float eps, float* out, bool bf16_act) noexcept {
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / float(n) + eps);
  for (int i = 0; i < n; ++i) out[i] = MaybeBf16(x[i] * inv, bf16_act);
}

// Centered RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w). Used by all 4 per-layer norms.
inline void CenteredRmsNorm(const float* x, const float* w, int n, float eps, float* out, bool bf16_act) noexcept {
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / float(n) + eps);
  for (int i = 0; i < n; ++i) out[i] = MaybeBf16(x[i] * inv * (1.0f + w[i]), bf16_act);
}

// Plain RMSNorm: x * rsqrt(mean(x^2) + eps) * w. Used by final model.language_model.norm.
inline void PlainRmsNorm(const float* x, const float* w, int n, float eps, float* out, bool bf16_act) noexcept {
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / float(n) + eps);
  for (int i = 0; i < n; ++i) out[i] = MaybeBf16(x[i] * inv * w[i], bf16_act);
}

inline void ApplyNeoXRope(float* x, int head_dim, float theta, int pos, bool bf16_act) noexcept {
  const int half = head_dim / 2;
  for (int i = 0; i < half; ++i) {
    const float inv_freq = 1.0f / std::pow(theta, float(2 * i) / float(head_dim));
    const float ang = float(pos) * inv_freq;
    const float c = std::cos(ang);
    const float s = std::sin(ang);
    const float a = x[i];
    const float b = x[i + half];
    x[i] = MaybeBf16(a * c - b * s, bf16_act);
    x[i + half] = MaybeBf16(b * c + a * s, bf16_act);
  }
}

inline void LinearRow(const HostLinear& lin, const float* x, float* y, int out_limit = -1) {
  const int O = out_limit > 0 ? std::min(out_limit, lin.out_dim) : lin.out_dim;
  if (lin.IsExl3()) {
    if (O == lin.out_dim) {
      crucible::exl3_host::HostMul1MatVec(lin.tiles.data(), lin.suh.data(), lin.svh.data(), nullptr, x, lin.in_dim,
                                          lin.out_dim, lin.k, y, /*match_device_f16_rounding=*/true);
    } else {
      std::vector<float> full(static_cast<size_t>(lin.out_dim));
      crucible::exl3_host::HostMul1MatVec(lin.tiles.data(), lin.suh.data(), lin.svh.data(), nullptr, x, lin.in_dim,
                                          lin.out_dim, lin.k, full.data(), /*match_device_f16_rounding=*/true);
      std::copy_n(full.data(), O, y);
    }
    return;
  }
  const int I = lin.in_dim;
  for (int o = 0; o < O; ++o) {
    const float* wr = lin.dense.data() + size_t(o) * size_t(I);
    float acc = 0.0f;
    for (int i = 0; i < I; ++i) acc += x[i] * wr[i];
    y[o] = acc;
  }
}

}  // namespace cpu_ops

// Raw unnormalized token embedding (used directly by DFlash2 drafter).
inline void EmbedTokenRawCpu(const HostModelWeights& w, int token, float* out) {
  const auto& g = w.geom;
  if (token < 0 || token >= g.vocab) throw std::out_of_range("muse_glimmer: token id out of range");
  std::copy_n(w.embed_tokens.data() + size_t(token) * size_t(g.hidden), g.hidden, out);
}

// Target normalized token embedding: weightless RMSNorm(embed_tokens[token], eps = rms_norm_eps).
inline void EmbedTokenTargetCpu(const HostModelWeights& w, int token, float* out, bool bf16_act = false) {
  const auto& g = w.geom;
  if (token < 0 || token >= g.vocab) throw std::out_of_range("muse_glimmer: token id out of range");
  const float* raw = w.embed_tokens.data() + size_t(token) * size_t(g.hidden);
  cpu_ops::WeightlessRmsNorm(raw, g.hidden, g.rms_norm_eps, out, bf16_act);
}

// Raw unscaled, unsoftcapped LM head projection over [0, vocab) (used by DFlash2 candidate scoring).
inline void ProjectLmHeadRawCpu(const HostModelWeights& w, const float* hidden_rows, int rows, float* out_logits) {
  const auto& g = w.geom;
  for (int r = 0; r < rows; ++r) {
    cpu_ops::LinearRow(w.lm_head, hidden_rows + size_t(r) * size_t(g.hidden),
                       out_logits + size_t(r) * size_t(g.vocab), g.vocab);
  }
}

// Runs target forward over `tokens` starting at `st.pos`.
// When `tree` is null: standard sequential causal forward, mutating `st` and advancing `st.pos += tokens.size()`.
// When `tree` is non-null: evaluates a rooted verification tree of `tokens.size() <= 32` rows against the
// read-only prefix `[0, st.pos)` WITHOUT mutating `st` (caller commits the accepted path separately).
// Returns `[all_rows ? tokens.size() : 1, vocab]` softcapped logits.
inline std::vector<float> ForwardTokensCpu(const HostModelWeights& w, std::span<const int> tokens,
                                           MuseGlimmerCpuState& st, bool all_rows = false, bool bf16_act = false,
                                           const CpuTapCapture* taps = nullptr,
                                           const crucible::dflash::TreePaths* tree = nullptr,
                                           std::span<const VisionSpan> images = {}) {
  const auto& g = w.geom;
  if (!g.IsValid() || !(st.geom == g)) throw std::invalid_argument("muse_glimmer: state geometry mismatch");
  const int R = int(tokens.size());
  if (R <= 0) throw std::invalid_argument("muse_glimmer: empty token batch");
  if (tree && R > crucible::dflash::kTreeRows) {
    throw std::invalid_argument("muse_glimmer: tree batch exceeds kTreeRows");
  }
  const int pos0 = st.pos;
  int max_depth = R - 1;
  if (tree) {
    max_depth = 0;
    for (int r = 0; r < R; ++r) max_depth = std::max(max_depth, int(tree->depth[r]));
  }
  if (pos0 + max_depth >= st.max_ctx) {
    throw std::out_of_range("muse_glimmer: sequence exceeds max_ctx");
  }
  if (taps && taps->num_taps > 0) {
    if (!taps->layer_ids || !taps->out || taps->capacity < R) {
      throw std::invalid_argument("muse_glimmer: invalid CPU tap capture buffer");
    }
  }

  const int D = g.hidden;
  const int I = g.intermediate;
  const int Q = g.QDim();
  const int KV = g.KvDim();
  const int HD = g.head_dim;
  const int gqa = g.GqaRatio();
  const float attn_scale = g.qk_scale_factor / std::sqrt(float(HD));

  std::vector<float> residual(size_t(R) * size_t(D));
  for (int r = 0; r < R; ++r) {
    EmbedTokenTargetCpu(w, tokens[size_t(r)], residual.data() + size_t(r) * size_t(D), bf16_act);
  }

  // HF scatters perception_emb_norm outputs AFTER embed_norm. The drafter still uses the raw table.
  CheckVisionSpans(images, tokens, D);
  for (const auto& image : images) {
    std::copy(image.rows.begin(), image.rows.end(), residual.begin() + image.offset * D);
  }

  std::vector<float> h(static_cast<size_t>(D)), q_row(static_cast<size_t>(Q)), gate_row(static_cast<size_t>(Q)),
      attn_out(static_cast<size_t>(Q));
  std::vector<float> o_row(static_cast<size_t>(D)), post_row(static_cast<size_t>(D));
  std::vector<float> mlp_g(static_cast<size_t>(I)), mlp_u(static_cast<size_t>(I)), mlp_d(static_cast<size_t>(D));
  std::vector<float> cur_k(size_t(R) * size_t(KV)), cur_v(size_t(R) * size_t(KV));
  std::vector<float> q_all(size_t(R) * size_t(Q)), gate_all(size_t(R) * size_t(Q));
  std::vector<float> scores;

  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    const bool is_full = g.IsFullAttn(l);
    const bool use_rope = g.UsesRope(l);

    // 1. Pre-attention norm + Q/K/V/Gate projections + QK norm + optional RoPE.
    for (int r = 0; r < R; ++r) {
      const int row_pos = pos0 + (tree ? int(tree->depth[r]) : r);
      cpu_ops::CenteredRmsNorm(residual.data() + size_t(r) * size_t(D), L.input_norm.data(), D, g.rms_norm_eps,
                               h.data(), bf16_act);
      float* qr = q_all.data() + size_t(r) * size_t(Q);
      float* kr = cur_k.data() + size_t(r) * size_t(KV);
      float* vr = cur_v.data() + size_t(r) * size_t(KV);
      float* gr = gate_all.data() + size_t(r) * size_t(Q);
      cpu_ops::LinearRow(L.q_proj, h.data(), qr);
      cpu_ops::LinearRow(L.k_proj, h.data(), kr);
      cpu_ops::LinearRow(L.v_proj, h.data(), vr);
      cpu_ops::LinearRow(L.gate_proj, h.data(), gr);
      for (int i = 0; i < KV; ++i) vr[i] = cpu_ops::MaybeBf16(vr[i], bf16_act);
      for (int hh = 0; hh < g.q_heads; ++hh) {
        float* qh = qr + size_t(hh) * size_t(HD);
        cpu_ops::WeightlessRmsNorm(qh, HD, g.rms_norm_eps, qh, bf16_act);
        if (use_rope) cpu_ops::ApplyNeoXRope(qh, HD, g.rope_theta, row_pos, bf16_act);
      }
      for (int hh = 0; hh < g.kv_heads; ++hh) {
        float* kh = kr + size_t(hh) * size_t(HD);
        cpu_ops::WeightlessRmsNorm(kh, HD, g.rms_norm_eps, kh, bf16_act);
        if (use_rope) cpu_ops::ApplyNeoXRope(kh, HD, g.rope_theta, row_pos, bf16_act);
      }
    }

    // 2. Causal / tree-masked GQA attention against prefix [0, pos0) and current batch rows.
    for (int r = 0; r < R; ++r) {
      const int row_depth = tree ? int(tree->depth[r]) : r;
      const int row_pos = pos0 + row_depth;
      const int k_min = is_full ? 0 : std::max(0, row_pos - g.sliding_window + 1);
      const float* qr = q_all.data() + size_t(r) * size_t(Q);
      const float* gr = gate_all.data() + size_t(r) * size_t(Q);

      for (int hh = 0; hh < g.q_heads; ++hh) {
        const int kvh = hh / gqa;
        const float* qh = qr + size_t(hh) * size_t(HD);
        scores.clear();
        float max_s = -INFINITY;

        // Prefix keys in [k_min, pos0).
        const int prefix_end = std::min(pos0, row_pos + 1);
        for (int p = k_min; p < prefix_end; ++p) {
          const float* kh = st.KeyRow(l, p) + size_t(kvh) * size_t(HD);
          float dot = 0.0f;
          for (int d = 0; d < HD; ++d) dot += qh[d] * kh[d];
          const float sc = dot * attn_scale;
          scores.push_back(sc);
          max_s = std::max(max_s, sc);
        }
        // In-batch keys in logical rank order 0..row_depth.
        for (int rank = 0; rank <= row_depth; ++rank) {
          const int pk = pos0 + rank;
          if (pk < k_min) continue;
          const int k_row = tree ? int(tree->key[r][rank]) : rank;
          const float* kh = cur_k.data() + size_t(k_row) * size_t(KV) + size_t(kvh) * size_t(HD);
          float dot = 0.0f;
          for (int d = 0; d < HD; ++d) dot += qh[d] * kh[d];
          const float sc = dot * attn_scale;
          scores.push_back(sc);
          max_s = std::max(max_s, sc);
        }

        float sum_exp = 0.0f;
        for (float& s : scores) {
          s = std::exp(s - max_s);
          sum_exp += s;
        }
        float* oh = attn_out.data() + size_t(hh) * size_t(HD);
        for (int d = 0; d < HD; ++d) {
          float acc = 0.0f;
          size_t idx = 0;
          for (int p = k_min; p < prefix_end; ++p, ++idx) {
            acc += scores[idx] * st.ValRow(l, p)[size_t(kvh) * size_t(HD) + size_t(d)];
          }
          for (int rank = 0; rank <= row_depth; ++rank) {
            const int pk = pos0 + rank;
            if (pk < k_min) continue;
            const int k_row = tree ? int(tree->key[r][rank]) : rank;
            acc += scores[idx] * cur_v[size_t(k_row) * size_t(KV) + size_t(kvh) * size_t(HD) + size_t(d)];
            ++idx;
          }
          const float val = cpu_ops::MaybeBf16(acc / sum_exp, bf16_act);
          const float gval = cpu_ops::Sigmoid(gr[size_t(hh) * size_t(HD) + size_t(d)]);
          oh[d] = cpu_ops::MaybeBf16(val * gval, bf16_act);
        }
      }

      // 3. o_proj -> post_attention_layernorm (eps = post_norm_eps) -> residual add.
      cpu_ops::LinearRow(L.o_proj, attn_out.data(), o_row.data());
      cpu_ops::CenteredRmsNorm(o_row.data(), L.post_attn_norm.data(), D, g.post_norm_eps, post_row.data(), bf16_act);
      float* res = residual.data() + size_t(r) * size_t(D);
      for (int i = 0; i < D; ++i) res[i] = cpu_ops::MaybeBf16(res[i] + post_row[i], bf16_act);

      // 4. MLP: pre_feedforward_layernorm -> SwiGLU -> post_feedforward_layernorm -> residual add.
      cpu_ops::CenteredRmsNorm(res, L.pre_ffn_norm.data(), D, g.rms_norm_eps, h.data(), bf16_act);
      cpu_ops::LinearRow(L.mlp_gate, h.data(), mlp_g.data());
      cpu_ops::LinearRow(L.mlp_up, h.data(), mlp_u.data());
      for (int i = 0; i < I; ++i) {
        mlp_g[i] = cpu_ops::MaybeBf16(cpu_ops::Silu(mlp_g[i]) * mlp_u[i], bf16_act);
      }
      cpu_ops::LinearRow(L.mlp_down, mlp_g.data(), mlp_d.data());
      cpu_ops::CenteredRmsNorm(mlp_d.data(), L.post_ffn_norm.data(), D, g.post_norm_eps, post_row.data(), bf16_act);
      for (int i = 0; i < D; ++i) res[i] = cpu_ops::MaybeBf16(res[i] + post_row[i], bf16_act);
    }

    // Commit K/V to state only on sequential (non-tree) forward.
    if (!tree) {
      for (int r = 0; r < R; ++r) {
        std::copy_n(cur_k.data() + size_t(r) * size_t(KV), KV, st.KeyRow(l, pos0 + r));
        std::copy_n(cur_v.data() + size_t(r) * size_t(KV), KV, st.ValRow(l, pos0 + r));
      }
    }

    // DFlash2 feature tap capture AFTER layer l (matching HF hidden_states[l + 1]).
    if (taps && taps->num_taps > 0) {
      for (int t_idx = 0; t_idx < taps->num_taps; ++t_idx) {
        if (taps->layer_ids[t_idx] == l) {
          const size_t feat_w = size_t(taps->num_taps) * size_t(D);
          for (int r = 0; r < R; ++r) {
            std::copy_n(residual.data() + size_t(r) * size_t(D), D,
                        taps->out + size_t(r) * feat_w + size_t(t_idx) * size_t(D));
          }
        }
      }
    }
  }

  if (!tree) st.pos += R;

  // Final non-centered RMSNorm + LM head + output_multiplier -> tanh softcap.
  const int out_rows = all_rows ? R : 1;
  const int first_row = all_rows ? 0 : (R - 1);
  std::vector<float> logits(size_t(out_rows) * size_t(g.vocab));
  std::vector<float> final_h(static_cast<size_t>(D));
  for (int i = 0; i < out_rows; ++i) {
    const int r = first_row + i;
    cpu_ops::PlainRmsNorm(residual.data() + size_t(r) * size_t(D), w.final_norm.data(), D, g.rms_norm_eps,
                          final_h.data(), bf16_act);
    float* row_out = logits.data() + size_t(i) * size_t(g.vocab);
    cpu_ops::LinearRow(w.lm_head, final_h.data(), row_out, g.vocab);
    for (int v = 0; v < g.vocab; ++v) {
      row_out[v] = cpu_ops::SoftcapLogit(row_out[v], g.output_multiplier, g.final_logit_softcap);
    }
  }
  return logits;
}

namespace cpu_ops {

using Rows = std::vector<float>;

inline Rows VisionLinear(const HostLinear& matrix, const Rows& x, const Rows& bias = {}, bool gelu = false) {
  const size_t n = x.size() / matrix.in_dim;
  Rows out(n * matrix.out_dim);
  for (size_t r = 0; r < n; ++r) {
    float* row = out.data() + r * matrix.out_dim;
    LinearRow(matrix, x.data() + r * matrix.in_dim, row);
    for (int j = 0; j < matrix.out_dim; ++j) {
      if (!bias.empty()) row[j] += bias[j];
      if (gelu) row[j] *= 0.5f * (1.0f + std::erf(row[j] / std::sqrt(2.0f)));
    }
  }
  return out;
}

inline Rows VisionNorm(const Rows& x, const HostVisionWeights::Norm& norm) {
  const size_t d = norm.weight.size();
  Rows out(x.size());
  for (size_t i = 0; i < x.size(); i += d) {
    float mean = 0, sum = 0;
    for (size_t j = 0; j < d; ++j) mean += x[i + j];
    mean /= float(d);
    for (size_t j = 0; j < d; ++j) {
      const float diff = x[i + j] - mean;
      sum += diff * diff;
    }
    const float inv = 1.0f / std::sqrt(sum / float(d) + VisionGeometry::eps);
    for (size_t j = 0; j < d; ++j) out[i + j] = (x[i + j] - mean) * inv * norm.weight[j] + norm.bias[j];
  }
  return out;
}

inline Rows VisionInput(const HostVisionWeights& w, const VisionGrid& grid, std::span<const uint8_t> rgb,
                        const std::vector<VisionPatch>& order) {
  const auto& v = w.geom;
  const int p = v.patch;
  Rows patch(v.patch_dim), out(size_t(grid.patches) * v.hidden);
  for (int i = 0; i < grid.patches; ++i) {
    const auto& info = order[i];
    const int base = (info.raster / grid.cols * grid.cols * p + info.raster % grid.cols) * p;
    for (int j = 0; j < v.patch_dim / 2; ++j) {
      const int pixel = base + (j / p % p) * grid.cols * p + j % p;
      const float value = float(rgb[3 * pixel + j / (p * p)]) * (1.0f / 255.0f);
      patch[j] = patch[j + v.patch_dim / 2] = (value - 0.5f) * 2.0f;
    }
    float* row = out.data() + size_t(i) * v.hidden;
    LinearRow(w.patch, patch.data(), row);
    for (int j = 0; j < v.hidden; ++j) {
      float pos = 0;
      for (int t = 0; t < 4; ++t) pos += info.weight[t] * w.positions[info.position[t] * v.hidden + j];
      row[j] += pos;
    }
  }
  return VisionNorm(out, w.pre);
}

inline void VisionRotate(Rows& x, const VisionGeometry& v, const VisionGrid& grid,
                         const std::vector<VisionPatch>& order) {
  const int dim = v.HeadDim();
  for (int r = 0; r < grid.patches; ++r) {
    const int raster = order[r].raster;
    for (int i = 0; i < dim / 2; ++i) {
      const int pos = 1 + (i < dim / 4 ? raster % grid.cols : raster / grid.cols);
      const float angle = float(pos) / std::pow(v.theta, float(i % (dim / 4)) / (dim / 4));
      const float c = std::cos(angle), s = std::sin(angle);
      for (int h = 0; h < v.q_heads; ++h) {
        float* pair = x.data() + r * v.hidden + h * dim + i;
        const float a = *pair, b = pair[dim / 2];
        *pair = c * a - s * b;
        pair[dim / 2] = c * b + s * a;
      }
    }
  }
}

inline Rows VisionAttention(const VisionGeometry& v, const std::vector<VisionPatch>& order, bool full,
                            const Rows& q, const Rows& k, const Rows& values) {
  const int dim = v.HeadDim();
  const float scale = 1.0f / std::sqrt(float(dim));
  Rows out(q.size()), scores(order.size());
  for (int i = 0; i < int(order.size()) * v.q_heads; ++i) {
    const auto& window = order[i / v.q_heads];
    const int start = full ? 0 : window.begin, end = full ? int(order.size()) : window.end;
    const int col = i % v.q_heads * dim;
    float peak = -std::numeric_limits<float>::infinity();
    for (int j = start; j < end; ++j) {
      float dot = 0;
      for (int t = 0; t < dim; ++t) dot += q[i * dim + t] * k[j * v.hidden + col + t];
      scores[j] = dot * scale;
      peak = std::max(peak, scores[j]);
    }
    float sum = 0;
    for (int j = start; j < end; ++j) {
      scores[j] = std::exp(scores[j] - peak);
      sum += scores[j];
    }
    for (int j = start; j < end; ++j) {
      const float prob = scores[j] / sum;
      for (int t = 0; t < dim; ++t) out[i * dim + t] += prob * values[j * v.hidden + col + t];
    }
  }
  return out;
}

inline Rows VisionShuffle(const VisionGeometry& v, const VisionGrid& grid, const std::vector<VisionPatch>& order,
                         const Rows& x) {
  Rows out(x.size());
  for (int i = 0; i < grid.patches; ++i) {
    const int y = order[i].raster / grid.cols, col = order[i].raster % grid.cols;
    const int token = (y / 2) * (grid.cols / 2) + col / 2;
    const int offset = 4 * token * v.hidden + 2 * (y % 2) + col % 2;
    for (int j = 0; j < v.hidden; ++j) out[offset + 4 * j] = x[i * v.hidden + j];
  }
  return out;
}

}  // namespace cpu_ops

inline std::vector<float> EncodeVisionCpu(const HostVisionWeights& w, int height, int width,
                                          std::span<const uint8_t> rgb) {
  using namespace cpu_ops;
  const auto& v = w.geom;
  const VisionGrid grid(height, width);
  if (rgb.size() != grid.Bytes()) throw std::invalid_argument("muse_glimmer: invalid image byte count");
  const auto order = VisionWindows(grid, v);
  Rows x = VisionInput(w, grid, rgb, order);
  for (int i = 0; i < v.layers; ++i) {
    const auto& l = w.layers[i];
    const Rows norm = VisionNorm(x, l.norm1);
    Rows q = VisionLinear(l.q, norm, l.qb), k = VisionLinear(l.k, norm, l.kb);
    VisionRotate(q, v, grid, order);
    VisionRotate(k, v, grid, order);
    const Rows attn = VisionAttention(v, order, v.Full(i), q, k, VisionLinear(l.v, norm, l.vb));
    const Rows projected = VisionLinear(l.output, attn, l.ob);
    for (size_t j = 0; j < x.size(); ++j) x[j] += projected[j];
    const Rows up = VisionLinear(l.up, VisionNorm(x, l.norm2), l.ub, true);
    const Rows down = VisionLinear(l.down, up, l.db);
    for (size_t j = 0; j < x.size(); ++j) x[j] += down[j];
  }
  x = VisionShuffle(v, grid, order, VisionNorm(x, w.post));
  x = VisionLinear(w.fc1, x, {}, true);
  x = VisionLinear(w.fc2, x, {}, true);
  x = VisionLinear(w.projection, x);
  for (size_t row = 0; row < x.size(); row += v.text) {
    WeightlessRmsNorm(x.data() + row, v.text, v.eps, x.data() + row, false);
  }
  return x;
}

}  // namespace crucible::muse_glimmer
