// SPDX-License-Identifier: Apache-2.0
// Pure-host C++20 CPU reference oracle for NemoChonk DFlash 2 drafters (both BF16 and EXL3 mul1 packs,
// both tap_mode="readout" causal-in-block [tlwu] and tap_mode="block_readout" bidirectional + NoPE [sh0wie /
// TensorFold / abliter8-ai]), including CandidateSelector linear + coupled-Gumbel + best-first tree planner.
#pragma once

#include "../../layers/keyed_noise.h"
#include "../../runtime/dflash_accept.h"
#include "../../runtime/dflash_tree.h"
#include "dflash2_pack.h"
#include "model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace crucible::nemochonk {

struct NemoDFlashCpuState {
  NemoDFlashGeometry geom;
  std::array<size_t, kDFlashMaxLayers> layer_elem_off = {};
  std::array<int, kDFlashMaxLayers> layer_valid = {};
  std::vector<uint16_t> k, v;
  int end = 0;
  int valid = 0;

  explicit NemoDFlashCpuState(const NemoDFlashGeometry& g) : geom(g) {
    if (!g.IsValid(/*allow_synthetic_target=*/true)) {
      throw std::invalid_argument("nemochonk dflash2: invalid state geometry");
    }
    size_t total = 0;
    for (int l = 0; l < g.layers; ++l) {
      layer_elem_off[size_t(l)] = total;
      total += size_t(g.LayerWindow(l)) * size_t(g.KvDim());
    }
    k.assign(total, 0);
    v.assign(total, 0);
  }

  void Reset() noexcept {
    end = 0;
    valid = 0;
    layer_valid.fill(0);
    std::fill(k.begin(), k.end(), 0);
    std::fill(v.begin(), v.end(), 0);
  }

  int RowsAt(int pos) const noexcept { return end == pos ? valid : 0; }

  int RowsAtLayer(int layer, int pos) const noexcept {
    if (end != pos || layer < 0 || layer >= geom.layers) return 0;
    return std::min(layer_valid[size_t(layer)], geom.LayerWindow(layer));
  }

  size_t RowOffset(int layer, int pos) const noexcept {
    const int win = geom.LayerWindow(layer);
    return layer_elem_off[size_t(layer)] + size_t(pos % win) * size_t(geom.KvDim());
  }

  bool Rewind(int target_end) noexcept {
    if (target_end < 0 || target_end > end) return false;
    if (target_end == end) return true;
    if (target_end == 0) {
      Reset();
      return true;
    }
    std::array<int, kDFlashMaxLayers> next_valid = {};
    int max_v = 0;
    for (int l = 0; l < geom.layers; ++l) {
      const int oldest = end - layer_valid[size_t(l)];
      if (target_end <= oldest) return false;
      next_valid[size_t(l)] = target_end - oldest;
      if (next_valid[size_t(l)] > max_v) max_v = next_valid[size_t(l)];
    }
    layer_valid = next_valid;
    end = target_end;
    valid = max_v;
    return true;
  }

  size_t ExpectedSnapshotBytes() const noexcept {
    if (valid <= 0 || end <= 0) return 0;
    size_t total_elems = 0;
    for (int l = 0; l < geom.layers; ++l) {
      total_elems += size_t(std::min(layer_valid[size_t(l)], geom.LayerWindow(l))) * size_t(geom.KvDim());
    }
    return total_elems * 2u * sizeof(uint16_t);
  }

  bool SaveSnapshot(DFlashKvSnapshot& out) const {
    if (valid <= 0 || end <= 0) return false;
    out = {};
    out.end = end;
    out.valid = valid;
    out.layers = geom.layers;
    out.kv_dim = geom.KvDim();
    size_t total = 0;
    for (int l = 0; l < geom.layers; ++l) {
      out.layer_rows[size_t(l)] = std::min(layer_valid[size_t(l)], geom.LayerWindow(l));
      total += size_t(out.layer_rows[size_t(l)]) * size_t(out.kv_dim);
    }
    out.k.resize(total);
    out.v.resize(total);
    size_t dst = 0;
    for (int l = 0; l < geom.layers; ++l) {
      const int rows = out.layer_rows[size_t(l)];
      const int first_pos = end - rows;
      for (int r = 0; r < rows; ++r) {
        const size_t src = RowOffset(l, first_pos + r);
        std::copy_n(k.data() + src, out.kv_dim, out.k.data() + dst);
        std::copy_n(v.data() + src, out.kv_dim, out.v.data() + dst);
        dst += size_t(out.kv_dim);
      }
    }
    return true;
  }

  bool RestoreSnapshot(const DFlashKvSnapshot& snap, int target_end) {
    if (target_end <= 0 || target_end > snap.end || snap.valid <= 0) return false;
    if (snap.layers != geom.layers || snap.kv_dim != geom.KvDim()) return false;
    size_t expected_elems = 0;
    std::array<int, kDFlashMaxLayers> next_valid = {};
    int max_v = 0;
    for (int l = 0; l < geom.layers; ++l) {
      const int saved_rows = snap.layer_rows[size_t(l)];
      if (saved_rows <= 0 || saved_rows > snap.end) return false;
      const int layer_oldest = snap.end - saved_rows;
      if (target_end <= layer_oldest) return false;
      const int n_keep = std::min(geom.LayerWindow(l), target_end - layer_oldest);
      next_valid[size_t(l)] = n_keep;
      if (n_keep > max_v) max_v = n_keep;
      expected_elems += size_t(saved_rows) * size_t(snap.kv_dim);
    }
    if (snap.k.size() != expected_elems || snap.v.size() != expected_elems) return false;

    size_t layer_base = 0;
    for (int l = 0; l < geom.layers; ++l) {
      const int saved_rows = snap.layer_rows[size_t(l)];
      const int layer_oldest = snap.end - saved_rows;
      const int n_keep = next_valid[size_t(l)];
      const int first_pos = target_end - n_keep;
      for (int r = 0; r < n_keep; ++r) {
        const size_t src = layer_base + size_t(first_pos + r - layer_oldest) * size_t(snap.kv_dim);
        const size_t dst = RowOffset(l, first_pos + r);
        std::copy_n(snap.k.data() + src, snap.kv_dim, k.data() + dst);
        std::copy_n(snap.v.data() + src, snap.kv_dim, v.data() + dst);
      }
      layer_base += size_t(saved_rows) * size_t(snap.kv_dim);
    }
    layer_valid = next_valid;
    end = target_end;
    valid = max_v;
    return true;
  }

  void CopyFrom(const NemoDFlashCpuState& src) {
    if (!(geom == src.geom)) throw std::invalid_argument("nemochonk dflash2: state geometry mismatch");
    k = src.k;
    v = src.v;
    layer_valid = src.layer_valid;
    end = src.end;
    valid = src.valid;
  }
};

namespace dflash2_cpu_ops {

inline float Bf(uint16_t b) noexcept { return NemoDFlashBf16ToF32(b); }

inline void LinearRow(const NemoDFlashHostLinear& lin, const float* x, float* out) {
  if (lin.IsExl3()) {
    crucible::exl3_host::HostMul1MatVec(lin.tiles.data(), lin.suh.data(), lin.svh.data(), nullptr, x, lin.in_dim,
                                        lin.out_dim, lin.k, out, /*match_device_f16_rounding=*/true);
    return;
  }
  for (int o = 0; o < lin.out_dim; ++o) {
    const float* wr = lin.dense.data() + size_t(o) * size_t(lin.in_dim);
    float acc = 0.0f;
    for (int i = 0; i < lin.in_dim; ++i) acc += x[i] * wr[i];
    out[o] = acc;
  }
}

inline void LinearHost(const NemoDFlashHostLinear& lin, const float* x, int rows, float* out) {
  for (int r = 0; r < rows; ++r) {
    float* dst = out + size_t(r) * size_t(lin.out_dim);
    LinearRow(lin, x + size_t(r) * size_t(lin.in_dim), dst);
    for (int o = 0; o < lin.out_dim; ++o) dst[o] = NemoDFlashRoundBf16(dst[o]);
  }
}

inline void RmsNormRow(const float* x, const float* w, int d, float eps, float* out) {
  float ss = 0.0f;
  for (int i = 0; i < d; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / float(d) + eps);
  for (int i = 0; i < d; ++i) out[i] = NemoDFlashRoundBf16(x[i] * inv * w[i]);
}

inline void HeadNormOptionalRope(float* x, const float* w, int head_dim, float eps, float theta, int pos,
                                 bool apply_rope) {
  const int half = head_dim / 2;
  float ss = 0.0f;
  for (int i = 0; i < head_dim; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / float(head_dim) + eps);
  std::vector<float> n(static_cast<size_t>(head_dim));
  for (int i = 0; i < head_dim; ++i) n[size_t(i)] = x[i] * inv * w[i];
  if (!apply_rope) {
    for (int i = 0; i < head_dim; ++i) x[i] = NemoDFlashRoundBf16(n[size_t(i)]);
    return;
  }
  for (int i = 0; i < half; ++i) {
    const float ang = float(pos) * NemoDFlashRopeInvFreq(theta, i, head_dim);
    const float cs = std::cos(ang), sn = std::sin(ang);
    const float a = n[size_t(i)], b = n[size_t(i + half)];
    x[i] = NemoDFlashRoundBf16(a * cs - b * sn);
    x[i + half] = NemoDFlashRoundBf16(b * cs + a * sn);
  }
}

inline void GroupedConv(const NemoDFlashGeometry& g, const float* x, const float* proj, const uint16_t* base,
                        int side, int rows, float* y) {
  const int D = g.hidden, G = g.ConvGroups(), GS = g.conv_group_size, T = g.conv_taps, NC = g.ConvProjOut();
  for (int t = 0; t < rows; ++t) {
    for (int c = 0; c < D; ++c) {
      const int grp = c / GS;
      float acc = 0.0f;
      for (int tap = 0; tap < T && tap <= t; ++tap) {
        const float delta = NemoDFlashRoundBf16(proj[size_t(t) * NC + size_t(side * T * G + tap * G + grp)]);
        const float coef = Bf(base[size_t(side * T + tap) * D + size_t(c)]) + delta;
        acc += coef * x[size_t(t - tap) * D + size_t(c)];
      }
      y[size_t(t) * D + size_t(c)] = NemoDFlashRoundBf16(acc);
    }
  }
}

inline void AddNorm(const NemoDFlashGeometry& g, const float* a, float* residual, const float* w, int rows,
                    float* h) {
  const int D = g.hidden;
  for (int t = 0; t < rows; ++t) {
    for (int c = 0; c < D; ++c) {
      const size_t i = size_t(t) * D + size_t(c);
      residual[i] = NemoDFlashRoundBf16(a[i] + residual[i]);
    }
    RmsNormRow(residual + size_t(t) * D, w, D, g.rms_norm_eps, h + size_t(t) * D);
  }
}

}  // namespace dflash2_cpu_ops

inline std::vector<float> ProjectNemoDFlashContext(const NemoDFlashHostWeights& w, const float* feats, int n) {
  const auto& g = w.geom;
  std::vector<float> proj(size_t(n) * size_t(g.hidden)), out(proj.size());
  dflash2_cpu_ops::LinearHost(w.fc, feats, n, proj.data());
  for (int r = 0; r < n; ++r) {
    dflash2_cpu_ops::RmsNormRow(proj.data() + size_t(r) * g.hidden, w.hidden_norm.data(), g.hidden, g.rms_norm_eps,
                                out.data() + size_t(r) * g.hidden);
  }
  return out;
}

inline void CommitNemoDFlashContext(const NemoDFlashHostWeights& w, const float* feats, int n, int pos0,
                                    NemoDFlashCpuState* st) {
  const auto& g = w.geom;
  if (!st || !(st->geom == g)) throw std::invalid_argument("nemochonk dflash2: state geometry mismatch");
  if (n < 0 || pos0 < 0 || pos0 > g.max_context - n) {
    throw std::out_of_range("nemochonk dflash2: context range out of bounds");
  }
  if (n == 0) return;
  const std::vector<float> ctx = ProjectNemoDFlashContext(w, feats, n);
  const int KV = g.KvDim(), HD = g.head_dim;
  std::vector<float> kbuf(size_t(n) * KV), vbuf(size_t(n) * KV);
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    const bool apply_rope = !g.layer_no_rope[size_t(l)];
    dflash2_cpu_ops::LinearHost(L.k_proj, ctx.data(), n, kbuf.data());
    dflash2_cpu_ops::LinearHost(L.v_proj, ctx.data(), n, vbuf.data());
    for (int r = 0; r < n; ++r) {
      for (int h = 0; h < g.kv_heads; ++h) {
        dflash2_cpu_ops::HeadNormOptionalRope(kbuf.data() + size_t(r) * KV + size_t(h) * HD, L.k_norm.data(), HD,
                                              g.rms_norm_eps, g.rope_theta, pos0 + r, apply_rope);
      }
      const size_t off = st->RowOffset(l, pos0 + r);
      for (int i = 0; i < KV; ++i) {
        st->k[off + size_t(i)] = NemoDFlashF32ToBf16(kbuf[size_t(r) * KV + size_t(i)]);
        st->v[off + size_t(i)] = NemoDFlashF32ToBf16(vbuf[size_t(r) * KV + size_t(i)]);
      }
    }
  }
  int max_v = 0;
  for (int l = 0; l < g.layers; ++l) {
    const int prev = (st->end == pos0) ? st->layer_valid[size_t(l)] : 0;
    const int nv = std::min(g.LayerWindow(l), prev + n);
    st->layer_valid[size_t(l)] = nv;
    if (nv > max_v) max_v = nv;
  }
  st->valid = max_v;
  st->end = pos0 + n;
}

inline void NemoDFlashBlockAttention(const NemoDFlashGeometry& g, const NemoDFlashCpuState& st, int layer, int pos,
                                     const float* q, const float* kb, const float* vb, float* out) {
  const int Bk = g.block_size, HD = g.head_dim, KV = g.KvDim(), Q = g.QDim();
  const float scale = 1.0f / std::sqrt(float(HD));
  const int win = g.LayerWindow(layer);
  const int ctx_rows = st.RowsAtLayer(layer, pos);
  std::vector<float> sc;
  for (int r = 0; r < Bk; ++r) {
    const int first = std::max(pos - ctx_rows, pos + r - win + 1);
    const int blk_end = g.is_causal ? (r + 1) : Bk;
    for (int h = 0; h < g.q_heads; ++h) {
      const int kvh = h / g.GqaRatio();
      const float* qr = q + size_t(r) * Q + size_t(h) * HD;
      sc.clear();
      float m = -INFINITY;
      for (int p = first; p < pos; ++p) {
        const uint16_t* kr = st.k.data() + st.RowOffset(layer, p) + size_t(kvh) * HD;
        float d = 0.0f;
        for (int i = 0; i < HD; ++i) d += qr[i] * NemoDFlashBf16ToF32(kr[i]);
        sc.push_back(d * scale);
        m = std::max(m, sc.back());
      }
      for (int j = 0; j < blk_end; ++j) {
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
          acc += sc[idx] * NemoDFlashBf16ToF32(st.v[st.RowOffset(layer, p) + size_t(kvh) * HD + size_t(i)]);
        }
        for (int j = 0; j < blk_end; ++j, ++idx) {
          acc += sc[idx] * vb[size_t(j) * KV + size_t(kvh) * HD + size_t(i)];
        }
        o[i] = NemoDFlashRoundBf16(acc / l);
      }
    }
  }
}

// embeds: [block_size, hidden] RAW target tok_embeddings rows for [anchor, mask_token_id x (B-1)].
// Returns final-norm hidden rows for proposal slots 1..B-1: [B-1, hidden].
inline std::vector<float> DraftNemoDFlashBlock(const NemoDFlashHostWeights& w, const NemoDFlashCpuState& st,
                                               const float* embeds, int pos) {
  const auto& g = w.geom;
  if (!(st.geom == g)) throw std::invalid_argument("nemochonk dflash2: state geometry mismatch");
  if (pos < 0 || pos > g.max_context - g.block_size) throw std::out_of_range("nemochonk dflash2: block position");
  const int Bk = g.block_size, D = g.hidden, Q = g.QDim(), KV = g.KvDim(), HD = g.head_dim, I = g.intermediate;
  const size_t BD = size_t(Bk) * D;
  std::vector<float> residual(BD), h(BD), y(BD), a(BD), m(BD);
  std::vector<float> proj(size_t(Bk) * g.ConvProjOut()), mlp_proj(proj.size());
  std::vector<float> q(size_t(Bk) * Q), kb(size_t(Bk) * KV), vb(size_t(Bk) * KV), att(size_t(Bk) * Q);
  std::vector<float> gate(size_t(Bk) * I), up(size_t(Bk) * I);

  for (size_t i = 0; i < BD; ++i) residual[i] = NemoDFlashRoundBf16(embeds[i]);
  for (int t = 0; t < Bk; ++t) {
    dflash2_cpu_ops::RmsNormRow(residual.data() + size_t(t) * D, w.layers[0].input_norm.data(), D, g.rms_norm_eps,
                                h.data() + size_t(t) * D);
  }
  const uint16_t* prev_mlp_base = nullptr;
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    const bool apply_rope = !g.layer_no_rope[size_t(l)];
    if (l > 0) {
      dflash2_cpu_ops::GroupedConv(g, m.data(), mlp_proj.data(), prev_mlp_base, 1, Bk, a.data());
      dflash2_cpu_ops::AddNorm(g, a.data(), residual.data(), L.input_norm.data(), Bk, h.data());
    }
    dflash2_cpu_ops::LinearHost(L.attn_conv_proj, h.data(), Bk, proj.data());
    dflash2_cpu_ops::GroupedConv(g, h.data(), proj.data(), L.attn_conv_base.data(), 0, Bk, y.data());
    dflash2_cpu_ops::LinearHost(L.q_proj, y.data(), Bk, q.data());
    dflash2_cpu_ops::LinearHost(L.k_proj, y.data(), Bk, kb.data());
    dflash2_cpu_ops::LinearHost(L.v_proj, y.data(), Bk, vb.data());
    for (int t = 0; t < Bk; ++t) {
      for (int hh = 0; hh < g.q_heads; ++hh) {
        dflash2_cpu_ops::HeadNormOptionalRope(q.data() + size_t(t) * Q + size_t(hh) * HD, L.q_norm.data(), HD,
                                              g.rms_norm_eps, g.rope_theta, pos + t, apply_rope);
      }
      for (int hh = 0; hh < g.kv_heads; ++hh) {
        dflash2_cpu_ops::HeadNormOptionalRope(kb.data() + size_t(t) * KV + size_t(hh) * HD, L.k_norm.data(), HD,
                                              g.rms_norm_eps, g.rope_theta, pos + t, apply_rope);
      }
    }
    NemoDFlashBlockAttention(g, st, l, pos, q.data(), kb.data(), vb.data(), att.data());
    dflash2_cpu_ops::LinearHost(L.o_proj, att.data(), Bk, m.data());
    dflash2_cpu_ops::GroupedConv(g, m.data(), proj.data(), L.attn_conv_base.data(), 1, Bk, a.data());
    dflash2_cpu_ops::AddNorm(g, a.data(), residual.data(), L.post_attn_norm.data(), Bk, h.data());
    dflash2_cpu_ops::LinearHost(L.mlp_conv_proj, h.data(), Bk, mlp_proj.data());
    dflash2_cpu_ops::GroupedConv(g, h.data(), mlp_proj.data(), L.mlp_conv_base.data(), 0, Bk, y.data());
    dflash2_cpu_ops::LinearHost(L.gate_proj, y.data(), Bk, gate.data());
    dflash2_cpu_ops::LinearHost(L.up_proj, y.data(), Bk, up.data());
    for (size_t i = 0; i < gate.size(); ++i) {
      const float x = gate[i];
      gate[i] = NemoDFlashRoundBf16((x / (1.0f + std::exp(-x))) * up[i]);
    }
    dflash2_cpu_ops::LinearHost(L.down_proj, gate.data(), Bk, m.data());
    prev_mlp_base = L.mlp_conv_base.data();
  }
  dflash2_cpu_ops::GroupedConv(g, m.data(), mlp_proj.data(), prev_mlp_base, 1, Bk, a.data());
  dflash2_cpu_ops::AddNorm(g, a.data(), residual.data(), w.norm.data(), Bk, h.data());
  return std::vector<float>(h.begin() + D, h.end());
}

// ---- CandidateSelector: Top-K, Lattice, Greedy/Coupled Linear Walk, and Best-First Tree Planner ---

inline void DFlashTopKFromLogits(const NemoDFlashGeometry& g, const float* logits, int rows, int* cand_ids,
                                 float* unary) {
  const int K = g.selector_top_k, V = g.vocab;
  std::vector<float> scaled(static_cast<size_t>(V));
  std::vector<int> idx(static_cast<size_t>(V));
  for (int e = 0; e < rows; ++e) {
    const float* row = logits + size_t(e) * size_t(V);
    for (int v = 0; v < V; ++v) {
      float lv = row[v] * g.output_multiplier;
      if (g.final_logit_softcap > 0.0f) lv = g.final_logit_softcap * std::tanh(lv / g.final_logit_softcap);
      scaled[size_t(v)] = lv;
      idx[size_t(v)] = v;
    }
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int x, int y) {
      return scaled[size_t(x)] > scaled[size_t(y)] || (scaled[size_t(x)] == scaled[size_t(y)] && x < y);
    });
    for (int c = 0; c < K; ++c) {
      cand_ids[e * K + c] = idx[size_t(c)];
      unary[e * K + c] = scaled[size_t(idx[size_t(c)])];
    }
  }
}

inline std::vector<float> DFlashSelectorHidden(const NemoDFlashHostWeights& w, const float* hidden, int rows) {
  std::vector<float> out(size_t(rows) * size_t(w.geom.selector_rank));
  dflash2_cpu_ops::LinearHost(w.sel_hidden_proj, hidden, rows, out.data());
  return out;
}

inline float DFlashEdgeScore(const NemoDFlashGeometry& g, const uint16_t* pred_row, const float* hproj,
                             const uint16_t* succ_row, float unary) {
  float dot = 0.0f;
  for (int r = 0; r < g.selector_rank; ++r) {
    dot += NemoDFlashRoundBf16(NemoDFlashBf16ToF32(pred_row[r]) * hproj[r]) * NemoDFlashBf16ToF32(succ_row[r]);
  }
  return unary + NemoDFlashRoundBf16(dot);
}

inline std::vector<float> BuildDFlashLattice(const NemoDFlashHostWeights& w, const float* hproj, const int* cand_ids,
                                             const float* unary, int rows, int anchor) {
  const auto& g = w.geom;
  const int K = g.selector_top_k, R = g.selector_rank;
  if (anchor < 0 || anchor >= g.vocab) throw std::out_of_range("nemochonk dflash2: anchor out of vocab");
  std::vector<float> s(size_t(rows) * size_t(K) * size_t(K));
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

inline void DFlashGreedyWalk(const NemoDFlashGeometry& g, const float* scores, const int* cand_ids, int rows,
                             int* path, int* tokens) {
  const int K = g.selector_top_k;
  int prev = 0;
  for (int e = 0; e < rows; ++e) {
    const float* row = scores + (size_t(e) * K + size_t(prev)) * K;
    int best = 0;
    for (int i = 1; i < K; ++i) {
      if (row[i] > row[best]) best = i;
    }
    path[e] = best;
    tokens[e] = cand_ids[e * K + best];
    prev = best;
  }
}

struct NemoDFlashTreeOptions {
  int max_nodes = 7;        // max draft nodes (excluding root anchor): 5->TREE_6, 7->TREE_8, 11->TREE_12, 15->TREE_16
  int root_branch = 4;      // max children expanded from anchor (slot 0)
  int deep_branch = 2;      // max children expanded from deeper nodes
  float min_prob = 0.03f;   // pruning threshold on cumulative reach probability
  double temperature = 0.0; // 0 = greedy; > 0 couples with KeyedUniform(seed, pos + 1 + slot, cand)
  uint64_t seed = 0;
  int pos = 0;              // absolute sequence position of anchor token
  bool couple_noise = true; // when temperature > 0, apply exact Gumbel-max coupling with target KeyedUniform
};

// Best-first CandidateSelector tree planner returning a rooted topological TreeWindow<16, 15>
// (row 0 = anchor, rows 1..count-1 = drafted nodes). Compatible with crucible::dflash::Layout/Walk.
inline dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1> PlanNemoDFlashTree(
    const NemoDFlashGeometry& g, const NemoDFlashHostWeights& w, const float* hproj, const int* cand_ids,
    const float* unary, int anchor, const NemoDFlashTreeOptions& opts = {}) {
  if (anchor < 0 || anchor >= g.vocab) throw std::out_of_range("nemochonk dflash2: anchor out of vocab");
  const int K = g.selector_top_k, R = g.selector_rank, P = g.Proposals();
  const int max_n = std::clamp(opts.max_nodes, 0, std::min(P, dflash::kBlockRows - 1));

  dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1> tree;
  tree.tokens[0] = anchor;
  if (max_n == 0) return tree;

  struct FrontierNode {
    int tok = -1;
    int parent = -1;  // tree row index (0 = anchor)
    int slot = 0;     // depth - 1 in [0..P-1]
    float cp = 0.0f;
    bool live = false;
  };
  constexpr int kFMax = 64;
  std::array<FrontierNode, kFMax> frontier{};
  int f_len = 0;

  int exp_tok = anchor;
  int exp_row = 0;
  int exp_slot = 0;
  float exp_cp = 1.0f;

  const float inv_t = opts.temperature > 0.0 ? float(1.0 / opts.temperature) : 1.0f;
  std::array<float, kDFlashMaxTopK> cscore{};
  std::array<float, kDFlashMaxTopK> cprob{};

  for (int step = 0; step < max_n; ++step) {
    if (exp_tok >= 0 && exp_tok < g.vocab && exp_slot < P) {
      const uint16_t* pred_row = w.sel_pred.data() + size_t(exp_tok) * size_t(R);
      const float* hr = hproj + size_t(exp_slot) * size_t(R);
      float best = -INFINITY;
      for (int c = 0; c < K; ++c) {
        const int cid = cand_ids[exp_slot * K + c];
        if (cid < 0 || cid >= g.vocab) {
          cscore[size_t(c)] = -INFINITY;
          continue;
        }
        float s = DFlashEdgeScore(g, pred_row, hr, w.sel_succ.data() + size_t(cid) * size_t(R),
                                  unary[exp_slot * K + c]);
        if (g.final_logit_softcap > 0.0f) {
          s = g.final_logit_softcap * std::tanh(s / g.final_logit_softcap);
        }
        if (opts.temperature > 0.0 && opts.couple_noise && std::isfinite(s)) {
          const double u = sampling::KeyedUniform(opts.seed, uint64_t(opts.pos + 1 + exp_slot), cid);
          s = float(double(s) / opts.temperature - std::log(-std::log(u)));
        }
        cscore[size_t(c)] = std::isfinite(s) ? s : -INFINITY;
        if (cscore[size_t(c)] > best) best = cscore[size_t(c)];
      }
      const float prob_scale = (opts.temperature > 0.0 && opts.couple_noise) ? 0.7f : inv_t;
      float den = 0.0f;
      for (int c = 0; c < K; ++c) {
        cprob[size_t(c)] = (std::isfinite(cscore[size_t(c)]) && std::isfinite(best))
                               ? std::exp((cscore[size_t(c)] - best) * prob_scale)
                               : 0.0f;
        den += cprob[size_t(c)];
      }
      if (den > 0.0f) {
        for (int c = 0; c < K; ++c) cprob[size_t(c)] /= den;
      }

      const int bcap = std::min((exp_row == 0) ? opts.root_branch : opts.deep_branch, K);
      uint32_t picked = 0;
      for (int rk = 0; rk < bcap; ++rk) {
        float best_p = -1.0f;
        int best_c = -1;
        for (int c = 0; c < K; ++c) {
          if ((picked & (1u << c)) != 0u) continue;
          const int cid = cand_ids[exp_slot * K + c];
          if (cid >= 0 && cid < g.vocab && cprob[size_t(c)] > best_p) {
            best_p = cprob[size_t(c)];
            best_c = c;
          }
        }
        if (best_c < 0 || best_p <= 0.0f) break;
        picked |= (1u << best_c);
        const float cp = exp_cp * best_p;
        if (cp < opts.min_prob && !(tree.count == 1 && f_len == 0 && rk == 0)) break;
        int ins = -1;
        for (int j = 0; j < f_len; ++j) {
          if (!frontier[size_t(j)].live) {
            ins = j;
            break;
          }
        }
        if (ins < 0 && f_len < kFMax) ins = f_len++;
        if (ins < 0) {
          float worst = cp;
          for (int j = 0; j < kFMax; ++j) {
            if (frontier[size_t(j)].live && frontier[size_t(j)].cp < worst) {
              worst = frontier[size_t(j)].cp;
              ins = j;
            }
          }
        }
        if (ins >= 0) {
          frontier[size_t(ins)] = {cand_ids[exp_slot * K + best_c], exp_row, exp_slot, cp, true};
        }
      }
    }

    int best_j = -1;
    float best_cp = -1.0f;
    int best_slot = 999;
    for (int j = 0; j < f_len; ++j) {
      if (!frontier[size_t(j)].live) continue;
      const auto& fn = frontier[size_t(j)];
      if (fn.cp > best_cp || (fn.cp == best_cp && fn.slot < best_slot)) {
        best_cp = fn.cp;
        best_slot = fn.slot;
        best_j = j;
      }
    }
    if (best_j < 0) break;
    const FrontierNode chosen = frontier[size_t(best_j)];
    frontier[size_t(best_j)].live = false;
    if (tree.Child(chosen.parent, chosen.tok) >= 0) {
      --step;  // Duplicate sibling under the same parent; skip without consuming budget.
      exp_tok = -1;
      continue;
    }
    const int new_row = tree.count;
    tree.Add(chosen.parent, chosen.tok);
    exp_tok = chosen.tok;
    exp_row = new_row;
    exp_slot = chosen.slot + 1;
    exp_cp = chosen.cp;
  }
  return tree;
}

}  // namespace crucible::nemochonk
