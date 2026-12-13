// Exact host FP32 oracle for the Inkling 2 Mini DFlash 2 drafter with BF16 materialization at the points where
// the upstream BF16 graph stores a tensor (sglang main dflash.py DFlash2DraftModel + CandidateSelector, Inkling patch).
//
// Flow for one draft step at position pos (anchor = last verified token, not yet in the draft context):
//   1. CommitDFlashContext: target features [n, num_taps * D] -> fc -> hidden_norm -> per layer k_proj/v_proj,
//      k_norm + NeoX RoPE -> BF16 sliding-window ring (window 2048, the window includes the query token).
//   2. DraftDFlashBlock: rows [anchor, MASK x (B-1)] embedded by the TARGET embed_norm(embed_tokens(id)), then
//      5 layers of pre-norm attention + SwiGLU MLP, each sublayer wrapped in a grouped dynamic 2-tap convolution
//      (prepare on the input, finish inside the next residual add + RMSNorm). Block attention is bidirectional
//      (config is_causal = false) over [context window | all B block rows]. Output: final norm rows 1..B-1.
//   3. DFlashCandidates: raw target unembed logits over [0, unpadded_vocab), top-K per proposal slot.
//   4. BuildDFlashLattice: score[e][p][c] = cap * tanh((unary[e][c] + <A[pred(e,p)] * Hproj(h_e), B[cand(e,c)]>) / cap)
//      with pred(0,p) = anchor and pred(e,p) = cand[e-1][p] (selector_softcap_mode = after_correction).
//   5. DFlashGreedyWalk (argmax path) or DFlashSampleWalk (inverse-CDF path + q rows for the lossless verify).
#pragma once

#include "dflash_pack.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

// BF16 K/V ring per draft layer. Rows [end - valid, end) are the contiguous context suffix.
struct Inkling2DFlashState {
  Inkling2DFlashGeometry geom;
  std::vector<uint16_t> k, v;  // [layers][window][kv_dim]
  int end = 0;
  int valid = 0;

  explicit Inkling2DFlashState(const Inkling2DFlashGeometry& g) : geom(g) {
    if (!g.IsValid()) throw std::invalid_argument("inkling2 dflash: invalid geometry for state");
    const size_t n = size_t(g.layers) * size_t(g.sliding_window) * size_t(g.KvDim());
    k.assign(n, 0);
    v.assign(n, 0);
  }
  int RowsAt(int pos) const noexcept { return end == pos ? valid : 0; }
  size_t RowOffset(int layer, int pos) const noexcept {
    return (size_t(layer) * size_t(geom.sliding_window) + size_t(pos % geom.sliding_window)) * size_t(geom.KvDim());
  }
};

namespace dflash_ops {

inline float Bf(uint16_t b) { return DFlashBf16ToF32(b); }

// out[r][o] = round_bf16(sum_i x[r][i] * W[o][i]); FP32 accumulation in index order.
inline void Linear(const float* x, int rows, const uint16_t* w, int out_dim, int in_dim, float* out) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + size_t(r) * size_t(in_dim);
    for (int o = 0; o < out_dim; ++o) {
      const uint16_t* wr = w + size_t(o) * size_t(in_dim);
      float acc = 0.0f;
      for (int i = 0; i < in_dim; ++i) acc += xr[i] * Bf(wr[i]);
      out[size_t(r) * size_t(out_dim) + size_t(o)] = DFlashRoundBf16(acc);
    }
  }
}

inline void RmsNormRow(const float* x, const uint16_t* w, int d, float eps, float* out) {
  float ss = 0.0f;
  for (int i = 0; i < d; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / float(d) + eps);
  for (int i = 0; i < d; ++i) out[i] = DFlashRoundBf16(x[i] * inv * Bf(w[i]));
}

// Per-head RMSNorm (FP32) + NeoX RoPE at pos, one BF16 rounding at the end.
inline void HeadNormRope(float* x, const uint16_t* w, int head_dim, float eps, float theta, int pos) {
  const int half = head_dim / 2;
  float ss = 0.0f;
  for (int i = 0; i < head_dim; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / float(head_dim) + eps);
  std::vector<float> n(static_cast<size_t>(head_dim));
  for (int i = 0; i < head_dim; ++i) n[size_t(i)] = x[i] * inv * Bf(w[i]);
  for (int i = 0; i < half; ++i) {
    const float ang = float(pos) * DFlashRopeInvFreq(theta, i, head_dim);
    const float cs = std::cos(ang), sn = std::sin(ang);
    const float a = n[size_t(i)], b = n[size_t(i + half)];
    x[i] = DFlashRoundBf16(a * cs - b * sn);
    x[i + half] = DFlashRoundBf16(b * cs + a * sn);
  }
}

// Grouped dynamic K-tap convolution over block rows. coef index = side * taps * G + tap * G + g.
// y[t][c] = round_bf16(sum_{tap <= t} (base[side][tap][c] + round_bf16(delta)) * x[t - tap][c]).
inline void GroupedConv(const Inkling2DFlashGeometry& g, const float* x, const float* proj, const uint16_t* base,
                        int side, int rows, float* y) {
  const int D = g.hidden, G = g.ConvGroups(), GS = g.conv_group_size, T = g.conv_taps, NC = g.ConvProjOut();
  for (int t = 0; t < rows; ++t) {
    for (int c = 0; c < D; ++c) {
      const int grp = c / GS;
      float acc = 0.0f;
      for (int tap = 0; tap < T && tap <= t; ++tap) {
        const float delta = DFlashRoundBf16(proj[size_t(t) * NC + size_t(side * T * G + tap * G + grp)]);
        const float coef = Bf(base[size_t(side * T + tap) * D + size_t(c)]) + delta;
        acc += coef * x[size_t(t - tap) * D + size_t(c)];
      }
      y[size_t(t) * D + size_t(c)] = DFlashRoundBf16(acc);
    }
  }
}

// residual = round(round(a) + residual); h = round(norm(residual)) for every row.
inline void AddNorm(const Inkling2DFlashGeometry& g, const float* a, float* residual, const uint16_t* w, int rows,
                    float* h) {
  const int D = g.hidden;
  for (int t = 0; t < rows; ++t) {
    for (int c = 0; c < D; ++c) {
      const size_t i = size_t(t) * D + size_t(c);
      residual[i] = DFlashRoundBf16(a[i] + residual[i]);
    }
    RmsNormRow(residual + size_t(t) * D, w, D, g.rms_norm_eps, h + size_t(t) * D);
  }
}

}  // namespace dflash_ops

// fc + hidden_norm over target features [n, num_taps * D] -> [n, D] (BF16 values).
inline std::vector<float> ProjectDFlashContext(const Inkling2DFlashWeights& w, const float* feats, int n) {
  const auto& g = w.geom;
  std::vector<float> proj(size_t(n) * size_t(g.hidden)), out(proj.size());
  dflash_ops::Linear(feats, n, w.fc.data(), g.hidden, g.FeatureWidth(), proj.data());
  for (int r = 0; r < n; ++r) {
    dflash_ops::RmsNormRow(proj.data() + size_t(r) * g.hidden, w.hidden_norm.data(), g.hidden, g.rms_norm_eps,
                           out.data() + size_t(r) * g.hidden);
  }
  return out;
}

// Writes context K/V for positions [pos0, pos0 + n). A gap (pos0 != end) drops the old suffix.
inline void CommitDFlashContext(const Inkling2DFlashWeights& w, const float* feats, int n, int pos0,
                                Inkling2DFlashState* st) {
  const auto& g = w.geom;
  if (!st || !(st->geom == g)) throw std::invalid_argument("inkling2 dflash: state geometry mismatch");
  if (n < 0 || pos0 < 0 || pos0 > g.max_context - n) throw std::out_of_range("inkling2 dflash: context out of range");
  if (n == 0) return;
  const std::vector<float> ctx = ProjectDFlashContext(w, feats, n);
  const int KV = g.KvDim(), HD = g.head_dim;
  std::vector<float> kbuf(size_t(n) * KV), vbuf(size_t(n) * KV);
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    dflash_ops::Linear(ctx.data(), n, L.k_proj.data(), KV, g.hidden, kbuf.data());
    dflash_ops::Linear(ctx.data(), n, L.v_proj.data(), KV, g.hidden, vbuf.data());
    for (int r = 0; r < n; ++r) {
      for (int h = 0; h < g.kv_heads; ++h) {
        dflash_ops::HeadNormRope(kbuf.data() + size_t(r) * KV + size_t(h) * HD, L.k_norm.data(), HD,
                                 g.rms_norm_eps, g.rope_theta, pos0 + r);
      }
      const size_t off = st->RowOffset(l, pos0 + r);
      for (int i = 0; i < KV; ++i) {
        st->k[off + size_t(i)] = DFlashF32ToBf16(kbuf[size_t(r) * KV + size_t(i)]);
        st->v[off + size_t(i)] = DFlashF32ToBf16(vbuf[size_t(r) * KV + size_t(i)]);
      }
    }
  }
  st->valid = std::min(g.sliding_window, st->RowsAt(pos0) + n);
  st->end = pos0 + n;
}

// Bidirectional sliding-window GQA over [context | block]. q [B, QDim] and kb/vb [B, KvDim] already normed/roped.
inline void DFlashBlockAttention(const Inkling2DFlashGeometry& g, const Inkling2DFlashState& st, int layer, int pos,
                                 const float* q, const float* kb, const float* vb, float* out) {
  const int Bk = g.block_size, HD = g.head_dim, KV = g.KvDim(), Q = g.QDim();
  const float scale = 1.0f / std::sqrt(float(HD));
  const int ctx_rows = st.RowsAt(pos);
  std::vector<float> sc;
  for (int r = 0; r < Bk; ++r) {
    const int first = std::max(pos - ctx_rows, pos + r - g.sliding_window + 1);
    for (int h = 0; h < g.q_heads; ++h) {
      const int kvh = h / g.GqaRatio();
      const float* qr = q + size_t(r) * Q + size_t(h) * HD;
      sc.clear();
      float m = -INFINITY;
      for (int p = first; p < pos; ++p) {
        const uint16_t* kr = st.k.data() + st.RowOffset(layer, p) + size_t(kvh) * HD;
        float d = 0.0f;
        for (int i = 0; i < HD; ++i) d += qr[i] * DFlashBf16ToF32(kr[i]);
        sc.push_back(d * scale);
        m = std::max(m, sc.back());
      }
      for (int j = 0; j < Bk; ++j) {
        const float* kr = kb + size_t(j) * KV + size_t(kvh) * HD;
        float d = 0.0f;
        for (int i = 0; i < HD; ++i) d += qr[i] * kr[i];
        sc.push_back(d * scale);
        m = std::max(m, sc.back());
      }
      float l = 0.0f;
      for (float& s : sc) {
        s = std::exp(s - m);
        l += s;
      }
      float* o = out + size_t(r) * Q + size_t(h) * HD;
      for (int i = 0; i < HD; ++i) {
        float acc = 0.0f;
        size_t idx = 0;
        for (int p = first; p < pos; ++p, ++idx) {
          acc += sc[idx] * DFlashBf16ToF32(st.v[st.RowOffset(layer, p) + size_t(kvh) * HD + size_t(i)]);
        }
        for (int j = 0; j < Bk; ++j, ++idx) acc += sc[idx] * vb[size_t(j) * KV + size_t(kvh) * HD + size_t(i)];
        o[i] = DFlashRoundBf16(acc / l);
      }
    }
  }
}

// Runs the drafter on one block. embeds: [B, D] target embed_norm(embed_tokens) rows for
// [anchor, MASK, ...]. Returns final-norm hidden rows for proposal slots 1..B-1: [B-1, D].
inline std::vector<float> DraftDFlashBlock(const Inkling2DFlashWeights& w, const Inkling2DFlashState& st,
                                           const float* embeds, int pos) {
  const auto& g = w.geom;
  if (!(st.geom == g)) throw std::invalid_argument("inkling2 dflash: state geometry mismatch");
  if (pos < 0 || pos > g.max_context - g.block_size) throw std::out_of_range("inkling2 dflash: block position");
  const int Bk = g.block_size, D = g.hidden, Q = g.QDim(), KV = g.KvDim(), HD = g.head_dim, I = g.intermediate;
  const size_t BD = size_t(Bk) * D;
  std::vector<float> residual(BD), h(BD), y(BD), a(BD), m(BD);
  std::vector<float> proj(size_t(Bk) * g.ConvProjOut()), mlp_proj(proj.size());
  std::vector<float> q(size_t(Bk) * Q), kb(size_t(Bk) * KV), vb(size_t(Bk) * KV), att(size_t(Bk) * Q);
  std::vector<float> gate(size_t(Bk) * I), up(size_t(Bk) * I);
  for (size_t i = 0; i < BD; ++i) residual[i] = DFlashRoundBf16(embeds[i]);
  for (int t = 0; t < Bk; ++t) {
    dflash_ops::RmsNormRow(residual.data() + size_t(t) * D, w.layers[0].input_norm.data(), D, g.rms_norm_eps,
                           h.data() + size_t(t) * D);
  }
  const uint16_t* prev_mlp_base = nullptr;
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    if (l > 0) {
      dflash_ops::GroupedConv(g, m.data(), mlp_proj.data(), prev_mlp_base, 1, Bk, a.data());
      dflash_ops::AddNorm(g, a.data(), residual.data(), L.input_norm.data(), Bk, h.data());
    }
    dflash_ops::Linear(h.data(), Bk, L.attn_conv_proj.data(), g.ConvProjOut(), D, proj.data());
    dflash_ops::GroupedConv(g, h.data(), proj.data(), L.attn_conv_base.data(), 0, Bk, y.data());
    dflash_ops::Linear(y.data(), Bk, L.q_proj.data(), Q, D, q.data());
    dflash_ops::Linear(y.data(), Bk, L.k_proj.data(), KV, D, kb.data());
    dflash_ops::Linear(y.data(), Bk, L.v_proj.data(), KV, D, vb.data());
    for (int t = 0; t < Bk; ++t) {
      for (int hh = 0; hh < g.q_heads; ++hh) {
        dflash_ops::HeadNormRope(q.data() + size_t(t) * Q + size_t(hh) * HD, L.q_norm.data(), HD, g.rms_norm_eps,
                                 g.rope_theta, pos + t);
      }
      for (int hh = 0; hh < g.kv_heads; ++hh) {
        dflash_ops::HeadNormRope(kb.data() + size_t(t) * KV + size_t(hh) * HD, L.k_norm.data(), HD,
                                 g.rms_norm_eps, g.rope_theta, pos + t);
      }
    }
    DFlashBlockAttention(g, st, l, pos, q.data(), kb.data(), vb.data(), att.data());
    dflash_ops::Linear(att.data(), Bk, L.o_proj.data(), D, Q, m.data());
    dflash_ops::GroupedConv(g, m.data(), proj.data(), L.attn_conv_base.data(), 1, Bk, a.data());
    dflash_ops::AddNorm(g, a.data(), residual.data(), L.post_attn_norm.data(), Bk, h.data());
    dflash_ops::Linear(h.data(), Bk, L.mlp_conv_proj.data(), g.ConvProjOut(), D, mlp_proj.data());
    dflash_ops::GroupedConv(g, h.data(), mlp_proj.data(), L.mlp_conv_base.data(), 0, Bk, y.data());
    dflash_ops::Linear(y.data(), Bk, L.gate_proj.data(), I, D, gate.data());
    dflash_ops::Linear(y.data(), Bk, L.up_proj.data(), I, D, up.data());
    for (size_t i = 0; i < gate.size(); ++i) {
      const float x = gate[i];
      gate[i] = DFlashRoundBf16(x / (1.0f + std::exp(-x)) * up[i]);
    }
    dflash_ops::Linear(gate.data(), Bk, L.down_proj.data(), D, I, m.data());
    prev_mlp_base = L.mlp_conv_base.data();
  }
  dflash_ops::GroupedConv(g, m.data(), mlp_proj.data(), prev_mlp_base, 1, Bk, a.data());
  dflash_ops::AddNorm(g, a.data(), residual.data(), w.norm.data(), Bk, h.data());
  return std::vector<float>(h.begin() + D, h.end());
}

// Top-K raw logits per proposal row. unembed: target head [>= unpadded_vocab, D] FP32 rows.
// Order: value descending, then id ascending. Logits are not softcapped (after_correction mode).
inline void DFlashCandidates(const Inkling2DFlashGeometry& g, const float* unembed, const float* hidden, int rows,
                             int* cand_ids, float* unary) {
  const int K = g.selector_top_k, D = g.hidden;
  std::vector<float> logits(size_t(g.unpadded_vocab));
  std::vector<int> idx(size_t(g.unpadded_vocab));
  for (int e = 0; e < rows; ++e) {
    const float* hr = hidden + size_t(e) * D;
    for (int v = 0; v < g.unpadded_vocab; ++v) {
      const float* wr = unembed + size_t(v) * D;
      float acc = 0.0f;
      for (int i = 0; i < D; ++i) acc += hr[i] * wr[i];
      logits[size_t(v)] = acc;
      idx[size_t(v)] = v;
    }
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int x, int y) {
      return logits[size_t(x)] > logits[size_t(y)] || (logits[size_t(x)] == logits[size_t(y)] && x < y);
    });
    for (int c = 0; c < K; ++c) {
      cand_ids[e * K + c] = idx[size_t(c)];
      unary[e * K + c] = logits[size_t(idx[size_t(c)])];
    }
  }
}

// Hproj(h) = round_bf16(hidden_projection(h)) for each proposal row: [rows, R].
inline std::vector<float> DFlashSelectorHidden(const Inkling2DFlashWeights& w, const float* hidden, int rows) {
  std::vector<float> out(size_t(rows) * size_t(w.geom.selector_rank));
  dflash_ops::Linear(hidden, rows, w.sel_hidden_proj.data(), w.geom.selector_rank, w.geom.hidden, out.data());
  return out;
}

// One edge score, the same arithmetic as the GPU kernel: dot = round(sum_r round(A*h) * B), then
// cap * tanh((unary + dot) / cap).
inline float DFlashEdgeScore(const Inkling2DFlashGeometry& g, const uint16_t* pred_row, const float* hproj,
                             const uint16_t* succ_row, float unary) {
  float dot = 0.0f;
  for (int r = 0; r < g.selector_rank; ++r) {
    dot += DFlashRoundBf16(DFlashBf16ToF32(pred_row[r]) * hproj[r]) * DFlashBf16ToF32(succ_row[r]);
  }
  return DFlashSoftcap(unary + DFlashRoundBf16(dot), g.final_logit_softcap);
}

// scores [rows, K, K]: scores[e][p][c]. Row 0 has the anchor as predecessor for every p.
inline std::vector<float> BuildDFlashLattice(const Inkling2DFlashWeights& w, const float* hproj, const int* cand_ids,
                                             const float* unary, int rows, int anchor) {
  const auto& g = w.geom;
  const int K = g.selector_top_k, R = g.selector_rank;
  if (anchor < 0 || anchor >= g.vocab) throw std::out_of_range("inkling2 dflash: anchor out of vocab");
  std::vector<float> s(size_t(rows) * K * K);
  for (int e = 0; e < rows; ++e) {
    for (int p = 0; p < K; ++p) {
      const int pred = e == 0 ? anchor : cand_ids[(e - 1) * K + p];
      for (int c = 0; c < K; ++c) {
        const int cid = cand_ids[e * K + c];
        s[(size_t(e) * K + p) * K + c] =
            DFlashEdgeScore(g, w.sel_pred.data() + size_t(pred) * R, hproj + size_t(e) * R,
                            w.sel_succ.data() + size_t(cid) * R, unary[e * K + c]);
      }
    }
  }
  return s;
}

inline int DFlashArgmax(const float* x, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i) {
    if (x[i] > x[best]) best = i;
  }
  return best;
}

// Greedy path: index[0] = argmax score[0][0][:], index[e] = argmax score[e][index[e-1]][:].
inline void DFlashGreedyWalk(const Inkling2DFlashGeometry& g, const float* scores, const int* cand_ids, int rows,
                             int* path, int* tokens) {
  const int K = g.selector_top_k;
  int prev = 0;
  for (int e = 0; e < rows; ++e) {
    const int i = DFlashArgmax(scores + (size_t(e) * K + size_t(prev)) * K, K);
    path[e] = i;
    tokens[e] = cand_ids[e * K + i];
    prev = i;
  }
}

// Softmax(x / temperature) over n in FP32.
inline void DFlashSoftmax(const float* x, int n, float temperature, float* p) {
  float m = -INFINITY;
  for (int i = 0; i < n; ++i) m = std::max(m, x[i] / temperature);
  float l = 0.0f;
  for (int i = 0; i < n; ++i) {
    p[i] = std::exp(x[i] / temperature - m);
    l += p[i];
  }
  for (int i = 0; i < n; ++i) p[i] /= l;
}

// Sampled path (sglang CandidateSelector.sample_path CPU law): index = #(u >= cumsum(p)), clamped to K-1.
// q[e][:] is the distribution that slot e was sampled from (over the K candidates), for the verify.
inline void DFlashSampleWalk(const Inkling2DFlashGeometry& g, const float* scores, const int* cand_ids, int rows,
                             const float* uniforms, float temperature, int* path, int* tokens, float* q) {
  const int K = g.selector_top_k;
  if (!(temperature > 0.0f)) throw std::invalid_argument("inkling2 dflash: sampled walk needs temperature > 0");
  int prev = 0;
  for (int e = 0; e < rows; ++e) {
    float* qe = q + size_t(e) * K;
    DFlashSoftmax(scores + (size_t(e) * K + size_t(prev)) * K, K, temperature, qe);
    float cum = 0.0f;
    int idx = 0;
    for (int c = 0; c < K; ++c) {
      cum += qe[c];
      if (uniforms[e] >= cum) ++idx;
    }
    idx = std::min(idx, K - 1);
    path[e] = idx;
    tokens[e] = cand_ids[e * K + idx];
    prev = idx;
  }
}

// Lossless verify for one slot (standard speculative sampling with a sparse q over K distinct candidates).
// Accept the draft token when u * q(x) < p(x). On reject, sample from max(p - q, 0) / Z.
inline bool DFlashAcceptDraft(float p_draft_token, float q_draft_token, float u) {
  return u * q_draft_token < p_draft_token;
}

// Residual distribution over the vocab, unnormalized: max(p[v] - q(v), 0). Returns Z (its sum).
inline double DFlashResidual(const float* p, int vocab, const int* cand_ids, const float* q_row, int K,
                             std::vector<double>* out) {
  out->assign(size_t(vocab), 0.0);
  for (int v = 0; v < vocab; ++v) (*out)[size_t(v)] = p[v];
  for (int c = 0; c < K; ++c) (*out)[size_t(cand_ids[c])] -= q_row[c];
  double z = 0.0;
  for (auto& x : *out) {
    x = std::max(x, 0.0);
    z += x;
  }
  return z;
}

}  // namespace crucible::inkling2
