// SPDX-License-Identifier: Apache-2.0
// Exact host CPU oracle for the Muse-Glimmer-1.5 DFlash 2 drafter (both EXL3 mul1 and dense BF16/F16/F32 packs).
//
// Matches upstream sglang/exllamav3 DFlash2DraftModel + CandidateSelector for Muse-Glimmer-1.5:
//   1. CommitDFlashContext: target post-layer features [n, 5 * D] -> fc -> hidden_norm -> per-layer k/v +
//      k_norm + NeoX RoPE -> BF16 SWA-2048 ring buffer.
//   2. DraftDFlashBlock: RAW target embed_tokens for [anchor, MASK x (B-1)] (NO embed_norm!) -> 5 conv-wrapped
//      bidirectional SWA transformer layers -> final norm rows 1..B-1.
//   3. DFlashCandidates: RAW target lm_head logits over [0, vocab) (NO target output_multiplier / softcap!),
//      top-K descending value / ascending id.
//   4. BuildDFlashLattice: score[e][p][c] = unary[e][c] + <A[pred(e,p)] * Hproj(h_e), B[cand(e,c)]>.
//   5. DFlashGreedyWalk / DFlashSampleWalk + shared crucible::dflash::Plan / Layout / Walk / RejectSample.
#pragma once

#include "../../runtime/dflash_accept.h"
#include "../../runtime/dflash_tree.h"
#include "cpu_forward.h"
#include "dflash_pack.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace crucible::muse_glimmer {

struct MuseGlimmerDFlashState {
  MuseGlimmerDFlashGeometry geom;
  std::vector<uint16_t> k, v;  // [layers][sliding_window][KvDim]
  int end = 0;
  int valid = 0;

  explicit MuseGlimmerDFlashState(const MuseGlimmerDFlashGeometry& g) : geom(g) {
    if (!g.IsValid()) throw std::invalid_argument("muse_glimmer dflash: invalid state geometry");
    const size_t n = size_t(g.layers) * size_t(g.sliding_window) * size_t(g.KvDim());
    k.assign(n, 0);
    v.assign(n, 0);
  }

  void Reset() noexcept {
    end = 0;
    valid = 0;
    std::fill(k.begin(), k.end(), 0);
    std::fill(v.begin(), v.end(), 0);
  }

  int RowsAt(int pos) const noexcept { return end == pos ? valid : 0; }
  size_t RowOffset(int layer, int pos) const noexcept {
    return (size_t(layer) * size_t(geom.sliding_window) + size_t(pos % geom.sliding_window)) * size_t(geom.KvDim());
  }
};

namespace dflash_ops {

inline float Bf(uint16_t b) noexcept { return DFlashBf16ToF32(b); }

inline void LinearDenseF32(const float* x, int rows, const float* w, int out_dim, int in_dim, float* out) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + size_t(r) * size_t(in_dim);
    for (int o = 0; o < out_dim; ++o) {
      const float* wr = w + size_t(o) * size_t(in_dim);
      float acc = 0.0f;
      for (int i = 0; i < in_dim; ++i) acc += xr[i] * wr[i];
      out[size_t(r) * size_t(out_dim) + size_t(o)] = DFlashRoundBf16(acc);
    }
  }
}

inline void LinearHost(const HostLinear& lin, const float* x, int rows, float* out) {
  for (int r = 0; r < rows; ++r) {
    float* dst = out + size_t(r) * size_t(lin.out_dim);
    cpu_ops::LinearRow(lin, x + size_t(r) * size_t(lin.in_dim), dst);
    for (int o = 0; o < lin.out_dim; ++o) dst[o] = DFlashRoundBf16(dst[o]);
  }
}

inline void RmsNormRow(const float* x, const float* w, int d, float eps, float* out) {
  float ss = 0.0f;
  for (int i = 0; i < d; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / float(d) + eps);
  for (int i = 0; i < d; ++i) out[i] = DFlashRoundBf16(x[i] * inv * w[i]);
}

inline void HeadNormRope(float* x, const float* w, int head_dim, float eps, float theta, int pos) {
  const int half = head_dim / 2;
  float ss = 0.0f;
  for (int i = 0; i < head_dim; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / float(head_dim) + eps);
  std::vector<float> n(static_cast<size_t>(head_dim));
  for (int i = 0; i < head_dim; ++i) n[size_t(i)] = x[i] * inv * w[i];
  for (int i = 0; i < half; ++i) {
    const float ang = float(pos) * DFlashRopeInvFreq(theta, i, head_dim);
    const float cs = std::cos(ang), sn = std::sin(ang);
    const float a = n[size_t(i)], b = n[size_t(i + half)];
    x[i] = DFlashRoundBf16(a * cs - b * sn);
    x[i + half] = DFlashRoundBf16(b * cs + a * sn);
  }
}

inline void GroupedConv(const MuseGlimmerDFlashGeometry& g, const float* x, const float* proj, const uint16_t* base,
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

inline void AddNorm(const MuseGlimmerDFlashGeometry& g, const float* a, float* residual, const float* w, int rows,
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

inline std::vector<float> ProjectDFlashContext(const MuseGlimmerDFlashWeights& w, const float* feats, int n) {
  const auto& g = w.geom;
  std::vector<float> proj(size_t(n) * size_t(g.hidden)), out(proj.size());
  dflash_ops::LinearHost(w.fc, feats, n, proj.data());
  for (int r = 0; r < n; ++r) {
    dflash_ops::RmsNormRow(proj.data() + size_t(r) * g.hidden, w.hidden_norm.data(), g.hidden, g.rms_norm_eps,
                           out.data() + size_t(r) * g.hidden);
  }
  return out;
}

inline void CommitDFlashContext(const MuseGlimmerDFlashWeights& w, const float* feats, int n, int pos0,
                                MuseGlimmerDFlashState* st) {
  const auto& g = w.geom;
  if (!st || !(st->geom == g)) throw std::invalid_argument("muse_glimmer dflash: state geometry mismatch");
  if (n < 0 || pos0 < 0 || pos0 > g.max_context - n) {
    throw std::out_of_range("muse_glimmer dflash: context range out of bounds");
  }
  if (n == 0) return;
  const std::vector<float> ctx = ProjectDFlashContext(w, feats, n);
  const int KV = g.KvDim(), HD = g.head_dim;
  std::vector<float> kbuf(size_t(n) * KV), vbuf(size_t(n) * KV);
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    dflash_ops::LinearHost(L.k_proj, ctx.data(), n, kbuf.data());
    dflash_ops::LinearHost(L.v_proj, ctx.data(), n, vbuf.data());
    for (int r = 0; r < n; ++r) {
      for (int h = 0; h < g.kv_heads; ++h) {
        dflash_ops::HeadNormRope(kbuf.data() + size_t(r) * KV + size_t(h) * HD, L.k_norm.data(), HD, g.rms_norm_eps,
                                 g.rope_theta, pos0 + r);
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

inline void DFlashBlockAttention(const MuseGlimmerDFlashGeometry& g, const MuseGlimmerDFlashState& st, int layer,
                                 int pos, const float* q, const float* kb, const float* vb, float* out) {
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

// embeds: [block_size, hidden] RAW target embed_tokens rows for [anchor, MASK x (B-1)] (NO embed_norm).
// Returns final-norm hidden rows for proposal slots 1..B-1: [B-1, hidden].
inline std::vector<float> DraftDFlashBlock(const MuseGlimmerDFlashWeights& w, const MuseGlimmerDFlashState& st,
                                           const float* embeds, int pos) {
  const auto& g = w.geom;
  if (!(st.geom == g)) throw std::invalid_argument("muse_glimmer dflash: state geometry mismatch");
  if (pos < 0 || pos > g.max_context - g.block_size) throw std::out_of_range("muse_glimmer dflash: block position");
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
    dflash_ops::LinearDenseF32(h.data(), Bk, L.attn_conv_proj.data(), g.ConvProjOut(), D, proj.data());
    dflash_ops::GroupedConv(g, h.data(), proj.data(), L.attn_conv_base.data(), 0, Bk, y.data());
    dflash_ops::LinearHost(L.q_proj, y.data(), Bk, q.data());
    dflash_ops::LinearHost(L.k_proj, y.data(), Bk, kb.data());
    dflash_ops::LinearHost(L.v_proj, y.data(), Bk, vb.data());
    for (int t = 0; t < Bk; ++t) {
      for (int hh = 0; hh < g.q_heads; ++hh) {
        dflash_ops::HeadNormRope(q.data() + size_t(t) * Q + size_t(hh) * HD, L.q_norm.data(), HD, g.rms_norm_eps,
                                 g.rope_theta, pos + t);
      }
      for (int hh = 0; hh < g.kv_heads; ++hh) {
        dflash_ops::HeadNormRope(kb.data() + size_t(t) * KV + size_t(hh) * HD, L.k_norm.data(), HD, g.rms_norm_eps,
                                 g.rope_theta, pos + t);
      }
    }
    DFlashBlockAttention(g, st, l, pos, q.data(), kb.data(), vb.data(), att.data());
    dflash_ops::LinearHost(L.o_proj, att.data(), Bk, m.data());
    dflash_ops::GroupedConv(g, m.data(), proj.data(), L.attn_conv_base.data(), 1, Bk, a.data());
    dflash_ops::AddNorm(g, a.data(), residual.data(), L.post_attn_norm.data(), Bk, h.data());
    dflash_ops::LinearDenseF32(h.data(), Bk, L.mlp_conv_proj.data(), g.ConvProjOut(), D, mlp_proj.data());
    dflash_ops::GroupedConv(g, h.data(), mlp_proj.data(), L.mlp_conv_base.data(), 0, Bk, y.data());
    dflash_ops::LinearHost(L.gate_proj, y.data(), Bk, gate.data());
    dflash_ops::LinearHost(L.up_proj, y.data(), Bk, up.data());
    for (size_t i = 0; i < gate.size(); ++i) {
      const float x = gate[i];
      gate[i] = DFlashRoundBf16((x / (1.0f + std::exp(-x))) * up[i]);
    }
    dflash_ops::LinearHost(L.down_proj, gate.data(), Bk, m.data());
    prev_mlp_base = L.mlp_conv_base.data();
  }
  dflash_ops::GroupedConv(g, m.data(), mlp_proj.data(), prev_mlp_base, 1, Bk, a.data());
  dflash_ops::AddNorm(g, a.data(), residual.data(), w.norm.data(), Bk, h.data());
  return std::vector<float>(h.begin() + D, h.end());
}

// Top-K raw unscaled target lm_head candidates per proposal row (value descending, id ascending).
inline void DFlashCandidates(const MuseGlimmerDFlashGeometry& g, const HostModelWeights& target, const float* hidden,
                             int rows, int* cand_ids, float* unary) {
  const int K = g.selector_top_k;
  std::vector<float> logits(size_t(rows) * size_t(g.vocab));
  ProjectLmHeadRawCpu(target, hidden, rows, logits.data());
  std::vector<int> idx(static_cast<size_t>(g.vocab));
  for (int e = 0; e < rows; ++e) {
    float* row = logits.data() + size_t(e) * size_t(g.vocab);
    for (int v = 0; v < g.vocab; ++v) {
      float lv = row[v] * g.output_multiplier;
      if (g.final_logit_softcap > 0.0f) lv = g.final_logit_softcap * std::tanh(lv / g.final_logit_softcap);
      row[v] = lv;
      idx[size_t(v)] = v;
    }
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int x, int y) {
      return row[x] > row[y] || (row[x] == row[y] && x < y);
    });
    for (int c = 0; c < K; ++c) {
      cand_ids[e * K + c] = idx[size_t(c)];
      unary[e * K + c] = row[idx[size_t(c)]];
    }
  }
}

inline std::vector<float> DFlashSelectorHidden(const MuseGlimmerDFlashWeights& w, const float* hidden, int rows) {
  std::vector<float> out(size_t(rows) * size_t(w.geom.selector_rank));
  dflash_ops::LinearDenseF32(hidden, rows, w.sel_hidden_proj.data(), w.geom.selector_rank, w.geom.hidden, out.data());
  return out;
}

inline float DFlashEdgeScore(const MuseGlimmerDFlashGeometry& g, const uint16_t* pred_row, const float* hproj,
                             const uint16_t* succ_row, float unary) {
  float dot = 0.0f;
  for (int r = 0; r < g.selector_rank; ++r) {
    dot += DFlashRoundBf16(DFlashBf16ToF32(pred_row[r]) * hproj[r]) * DFlashBf16ToF32(succ_row[r]);
  }
  return unary + DFlashRoundBf16(dot);
}

inline std::vector<float> BuildDFlashLattice(const MuseGlimmerDFlashWeights& w, const float* hproj, const int* cand_ids,
                                             const float* unary, int rows, int anchor) {
  const auto& g = w.geom;
  const int K = g.selector_top_k, R = g.selector_rank;
  if (anchor < 0 || anchor >= g.vocab) throw std::out_of_range("muse_glimmer dflash: anchor out of vocab");
  std::vector<float> s(size_t(rows) * K * K);
  for (int e = 0; e < rows; ++e) {
    for (int p = 0; p < K; ++p) {
      const int pred = e == 0 ? anchor : cand_ids[(e - 1) * K + p];
      for (int c = 0; c < K; ++c) {
        const int cid = cand_ids[e * K + c];
        s[(size_t(e) * K + p) * K + c] = DFlashEdgeScore(g, w.sel_pred.data() + size_t(pred) * R,
                                                         hproj + size_t(e) * R, w.sel_succ.data() + size_t(cid) * R,
                                                         unary[e * K + c]);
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

inline void DFlashGreedyWalk(const MuseGlimmerDFlashGeometry& g, const float* scores, const int* cand_ids, int rows,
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

inline void DFlashSoftmax(const float* x, int n, float temperature, float* p) {
  float m = -INFINITY;
  for (int i = 0; i < n; ++i) m = std::max(m, x[i]);
  float l = 0.0f;
  for (int i = 0; i < n; ++i) {
    p[i] = std::exp((x[i] - m) / temperature);
    l += p[i];
  }
  for (int i = 0; i < n; ++i) p[i] /= l;
}

inline void DFlashSampleWalk(const MuseGlimmerDFlashGeometry& g, const float* scores, const int* cand_ids, int rows,
                             const float* uniforms, float temperature, int* path, int* tokens, float* q) {
  const int K = g.selector_top_k;
  if (!(temperature > 0.0f)) throw std::invalid_argument("muse_glimmer dflash: sampled walk needs temperature > 0");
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

}  // namespace crucible::muse_glimmer
