// Pure-host FP32 CPU reference implementation for glm5_next_vision (GLM-5.3-Flash multimodal vision tower):
//   - 3D patch embedding (temporal_patch_size=2, patch_size=14, in_channels=3 -> hidden_size=1024) with bias
//   - 24-layer ViT with RMSNorm, biased QKV/proj, Q/K RMSNorm, 2D RoPE, bidirectional MHA, and biased SwiGLU MLP
//   - post_layernorm -> 2x2 spatial downsample/merge -> merger.proj -> post_projection_norm -> SwiGLU projector (10240 -> 4096)
#pragma once

#include "cpu_ref.h"
#include "geometry.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace crucible::glm5next {

struct VisionBlockWeightsRef {
  const float* norm1 = nullptr;          // [H]
  const float* qkv_w = nullptr;          // [3*H, H]
  const float* qkv_b = nullptr;          // [3*H] (optional when attention_bias=false)
  const float* q_norm = nullptr;         // [head_dim] (optional)
  const float* k_norm = nullptr;         // [head_dim] (optional)
  const float* proj_w = nullptr;         // [H, H]
  const float* proj_b = nullptr;         // [H]
  const float* norm2 = nullptr;          // [H]
  const float* mlp_gate_w = nullptr;     // [I, H]
  const float* mlp_gate_b = nullptr;     // [I]
  const float* mlp_up_w = nullptr;       // [I, H]
  const float* mlp_up_b = nullptr;       // [I]
  const float* mlp_down_w = nullptr;     // [H, I]
  const float* mlp_down_b = nullptr;     // [H]
};

struct VisionTowerWeightsRef {
  // Patch embed: [hidden, in_channels * temporal_patch_size * patch_size * patch_size]
  const float* patch_embed_w = nullptr;
  const float* patch_embed_b = nullptr;  // [hidden]
  std::vector<VisionBlockWeightsRef> blocks;
  const float* post_layernorm = nullptr;  // [hidden]
  // 2x2 spatial downsample: [out_hidden, hidden * merge * merge] + bias [out_hidden]
  const float* downsample_w = nullptr;
  const float* downsample_b = nullptr;
  // Merger projection + norm + clamped SwiGLU projector (out_hidden -> projection_intermediate -> out_hidden).
  const float* merger_proj_w = nullptr;              // [out_hidden, out_hidden]
  const float* merger_post_norm_w = nullptr;         // [out_hidden]
  const float* merger_post_norm_b = nullptr;         // [out_hidden]
  const float* merger_gate_w = nullptr;              // [proj_inter, out_hidden]
  const float* merger_up_w = nullptr;                // [proj_inter, out_hidden]
  const float* merger_down_w = nullptr;              // [out_hidden, proj_inter]
};

// 2D axial RoPE matching Glm5NextVisionRotaryEmbedding + apply_rotary_pos_emb_vision (modeling_glm5_next.py:185-203, 365-398):
//   freqs = concat([h_pos * inv_freq, w_pos * inv_freq]) where inv_freq[k] = 1 / theta^(2k / (head_dim/2))
//   cos = concat([freqs, freqs]), sin = concat([freqs, freqs]), rotate_half((-x2, x1)).
inline void ApplyVision2DRope(float* vec, int head_dim, int h_pos, int w_pos, float theta = 10000.0f) {
  if ((head_dim % 4) != 0) throw std::invalid_argument("glm5next vision: head_dim must be a multiple of 4 for 2D RoPE");
  const int half = head_dim / 2;
  const int quarter = head_dim / 4;
  for (int k = 0; k < quarter; ++k) {
    const double inv_freq = 1.0 / std::pow(double(theta), double(2 * k) / double(half));
    const double ah = double(h_pos) * inv_freq;
    const double ch = std::cos(ah), sh = std::sin(ah);
    const double xh0 = double(vec[k]), xh1 = double(vec[k + half]);
    vec[k] = float(xh0 * ch - xh1 * sh);
    vec[k + half] = float(xh1 * ch + xh0 * sh);

    const double aw = double(w_pos) * inv_freq;
    const double cw = std::cos(aw), sw = std::sin(aw);
    const double xw0 = double(vec[quarter + k]), xw1 = double(vec[quarter + k + half]);
    vec[quarter + k] = float(xw0 * cw - xw1 * sw);
    vec[quarter + k + half] = float(xw1 * cw + xw0 * sw);
  }
}

// Extracts (grid_h * grid_w) 3D patches from [in_channels, temporal_patch_size, H_px, W_px] and projects to [N, hidden].
inline std::vector<float> VisionPatchEmbed3D(const Glm5NextVisionGeometry& vg, const float* pixels_cthw, int grid_h,
                                             int grid_w, const float* weight, const float* bias) {
  if (!vg.IsValid()) throw std::invalid_argument("glm5next vision: invalid vision geometry");
  if (grid_h <= 0 || grid_w <= 0 || (grid_h % vg.spatial_merge_size) != 0 || (grid_w % vg.spatial_merge_size) != 0) {
    throw std::invalid_argument("glm5next vision: grid_h and grid_w must be positive multiples of spatial_merge_size");
  }
  const int H_px = grid_h * vg.patch_size;
  const int W_px = grid_w * vg.patch_size;
  const int patch_dim = vg.in_channels * vg.temporal_patch_size * vg.patch_size * vg.patch_size;
  const int n_patches = grid_h * grid_w;
  std::vector<float> out(size_t(n_patches) * size_t(vg.hidden_size), 0.0f);
  std::vector<float> patch_buf(static_cast<size_t>(patch_dim));

  for (int gh = 0; gh < grid_h; ++gh) {
    for (int gw = 0; gw < grid_w; ++gw) {
      int k = 0;
      for (int c = 0; c < vg.in_channels; ++c) {
        for (int t = 0; t < vg.temporal_patch_size; ++t) {
          for (int ph = 0; ph < vg.patch_size; ++ph) {
            const int y = gh * vg.patch_size + ph;
            for (int pw = 0; pw < vg.patch_size; ++pw) {
              const int x = gw * vg.patch_size + pw;
              const size_t idx =
                  ((size_t(c) * size_t(vg.temporal_patch_size) + size_t(t)) * size_t(H_px) + size_t(y)) * size_t(W_px) +
                  size_t(x);
              patch_buf[size_t(k++)] = pixels_cthw[idx];
            }
          }
        }
      }
      const int tok = gh * grid_w + gw;
      MatVecBias(weight, bias, patch_buf.data(), vg.hidden_size, patch_dim,
                 out.data() + size_t(tok) * size_t(vg.hidden_size));
    }
  }
  return out;
}

// A sampled row still attends to all keys. This keeps full-grid CPU checks linear in the patch count.
inline void VisionAttentionRow(const float* q, const float* k, const float* v, int N, int nh, int hd,
                               int t, int h, double* scores, float* attn_out) {
  const double scale = 1.0 / std::sqrt(double(hd));
  const float* qh = q + (size_t(t) * size_t(nh) + size_t(h)) * size_t(hd);
  double max_s = -std::numeric_limits<double>::infinity();
  for (int s = 0; s < N; ++s) {
    const float* kh = k + (size_t(s) * size_t(nh) + size_t(h)) * size_t(hd);
    double dot = 0.0;
    for (int d = 0; d < hd; ++d) dot += double(qh[d]) * double(kh[d]);
    scores[size_t(s)] = dot * scale;
    max_s = std::max(max_s, scores[size_t(s)]);
  }
  double sum_e = 0.0;
  for (int s = 0; s < N; ++s) {
    scores[size_t(s)] = std::exp(scores[size_t(s)] - max_s);
    sum_e += scores[size_t(s)];
  }
  const double inv_e = 1.0 / sum_e;
  float* oh = attn_out + (size_t(t) * size_t(nh) + size_t(h)) * size_t(hd);
  for (int d = 0; d < hd; ++d) {
    double acc = 0.0;
    for (int s = 0; s < N; ++s) {
      const float* vh = v + (size_t(s) * size_t(nh) + size_t(h)) * size_t(hd);
      acc += (scores[size_t(s)] * inv_e) * double(vh[d]);
    }
    oh[d] = float(acc);
  }
}

// Single ViT block: RMSNorm -> QKV (biased) -> Q/K norm + 2D RoPE -> full bidirectional MHA -> proj -> res ->
// RMSNorm -> biased ClampedSwiGLU MLP -> res.
inline void VisionBlockForward(const Glm5NextVisionGeometry& vg, const VisionBlockWeightsRef& blk, int grid_h,
                               int grid_w, float* x_nxh) {
  const int N = grid_h * grid_w;
  const int H = vg.hidden_size;
  const int I = vg.intermediate_size;
  const int nh = vg.num_heads;
  const int hd = vg.HeadDim();

  std::vector<float> q(size_t(N * H));
  std::vector<float> k(size_t(N * H));
  std::vector<float> v(size_t(N * H));
  std::vector<float> norm_buf(static_cast<size_t>(H));
  std::vector<float> qkv_buf(size_t(3 * H));

  for (int t = 0; t < N; ++t) {
    const int gh = t / grid_w;
    const int gw = t % grid_w;
    RmsNorm(x_nxh + size_t(t) * size_t(H), blk.norm1, H, vg.rms_norm_eps, norm_buf.data());
    MatVecBias(blk.qkv_w, vg.attention_bias ? blk.qkv_b : nullptr, norm_buf.data(), 3 * H, H, qkv_buf.data());
    for (int h = 0; h < nh; ++h) {
      float* qh = q.data() + (size_t(t) * size_t(nh) + size_t(h)) * size_t(hd);
      float* kh = k.data() + (size_t(t) * size_t(nh) + size_t(h)) * size_t(hd);
      float* vh = v.data() + (size_t(t) * size_t(nh) + size_t(h)) * size_t(hd);
      std::memcpy(qh, qkv_buf.data() + size_t(h * hd), size_t(hd) * sizeof(float));
      std::memcpy(kh, qkv_buf.data() + size_t(H + h * hd), size_t(hd) * sizeof(float));
      std::memcpy(vh, qkv_buf.data() + size_t(2 * H + h * hd), size_t(hd) * sizeof(float));
      if (blk.q_norm) RmsNorm(qh, blk.q_norm, hd, vg.rms_norm_eps, qh);
      if (blk.k_norm) RmsNorm(kh, blk.k_norm, hd, vg.rms_norm_eps, kh);
      ApplyVision2DRope(qh, hd, gh, gw);
      ApplyVision2DRope(kh, hd, gh, gw);
    }
  }

  // Bidirectional multi-head self-attention.
  std::vector<float> attn_out(size_t(N * H), 0.0f);
  std::vector<double> scores(static_cast<size_t>(N));
  for (int t = 0; t < N; ++t) {
    for (int h = 0; h < nh; ++h) {
      VisionAttentionRow(q.data(), k.data(), v.data(), N, nh, hd, t, h, scores.data(), attn_out.data());
    }
  }

  // Output projection + residual, then norm2 + biased ClampedSwiGLU MLP + residual.
  std::vector<float> proj_buf(static_cast<size_t>(H));
  std::vector<float> g_buf(static_cast<size_t>(I));
  std::vector<float> u_buf(static_cast<size_t>(I));
  std::vector<float> mid_buf(static_cast<size_t>(I));
  for (int t = 0; t < N; ++t) {
    float* xt = x_nxh + size_t(t) * size_t(H);
    MatVecBias(blk.proj_w, vg.attention_bias ? blk.proj_b : nullptr, attn_out.data() + size_t(t) * size_t(H), H, H,
               proj_buf.data());
    for (int i = 0; i < H; ++i) xt[i] += proj_buf[size_t(i)];

    RmsNorm(xt, blk.norm2, H, vg.rms_norm_eps, norm_buf.data());
    MatVecBias(blk.mlp_gate_w, blk.mlp_gate_b, norm_buf.data(), I, H, g_buf.data());
    MatVecBias(blk.mlp_up_w, blk.mlp_up_b, norm_buf.data(), I, H, u_buf.data());
    for (int i = 0; i < I; ++i) mid_buf[size_t(i)] = ClampedSwiGlu(g_buf[size_t(i)], u_buf[size_t(i)], vg.swiglu_limit);
    MatVecBias(blk.mlp_down_w, blk.mlp_down_b, mid_buf.data(), H, I, proj_buf.data());
    for (int i = 0; i < H; ++i) xt[i] += proj_buf[size_t(i)];
  }
}

// 2x2 spatial merge + downsample + merger projection + post_projection_norm + ClampedSwiGLU projector to out_hidden_size.
// Returns [(grid_h / merge) * (grid_w / merge), out_hidden_size].
inline std::vector<float> VisionSpatialMergeAndProject(const Glm5NextVisionGeometry& vg, const VisionTowerWeightsRef& w,
                                                       const float* x_nxh, int grid_h, int grid_w) {
  const int m = vg.spatial_merge_size;
  const int out_h = grid_h / m;
  const int out_w = grid_w / m;
  const int n_merged = out_h * out_w;
  const int H = vg.hidden_size;
  const int merged_w = vg.MergedWidth();
  const int D_out = vg.out_hidden_size;
  const int P_inter = vg.projection_intermediate_size;

  std::vector<float> normed(size_t(grid_h * grid_w * H));
  for (int t = 0; t < grid_h * grid_w; ++t) {
    RmsNorm(x_nxh + size_t(t) * size_t(H), w.post_layernorm, H, vg.rms_norm_eps,
            normed.data() + size_t(t) * size_t(H));
  }

  std::vector<float> out(size_t(n_merged) * size_t(D_out));
  std::vector<float> patch_cat(static_cast<size_t>(merged_w));
  std::vector<float> ds(static_cast<size_t>(D_out));
  std::vector<float> proj(static_cast<size_t>(D_out));
  std::vector<float> pn(static_cast<size_t>(D_out));
  std::vector<float> mlp(static_cast<size_t>(D_out));

  for (int mh = 0; mh < out_h; ++mh) {
    for (int mw = 0; mw < out_w; ++mw) {
      // Channel-major [d, dh, dw] layout matching PyTorch Conv2d downsample.weight [O, C, dh, dw].
      for (int d = 0; d < H; ++d) {
        for (int dh = 0; dh < m; ++dh) {
          for (int dw = 0; dw < m; ++dw) {
            const int tok = (mh * m + dh) * grid_w + (mw * m + dw);
            const size_t dst_idx = (size_t(d) * size_t(m) + size_t(dh)) * size_t(m) + size_t(dw);
            patch_cat[dst_idx] = normed[size_t(tok) * size_t(H) + size_t(d)];
          }
        }
      }
      MatVecBias(w.downsample_w, w.downsample_b, patch_cat.data(), D_out, merged_w, ds.data());
      MatVec(w.merger_proj_w, ds.data(), D_out, D_out, proj.data());
      LayerNorm(proj.data(), w.merger_post_norm_w, w.merger_post_norm_b, D_out, vg.rms_norm_eps, pn.data());
      // Glm5NextVisionPatchMerger applies nn.GELU() after post_projection_norm (modeling_glm5_next.py:860).
      for (int i = 0; i < D_out; ++i) {
        const double x = double(pn[size_t(i)]);
        pn[size_t(i)] = float(0.5 * x * (1.0 + std::erf(x * 0.70710678118654752440)));
      }
      DenseSwiGluMlp(pn.data(), w.merger_gate_w, w.merger_up_w, w.merger_down_w, D_out, P_inter, vg.swiglu_limit,
                     mlp.data());
      std::memcpy(out.data() + size_t(mh * out_w + mw) * size_t(D_out), mlp.data(), size_t(D_out) * sizeof(float));
    }
  }
  return out;
}

// End-to-end glm5_next_vision forward pass: pixels [C, T_p, H_px, W_px] -> visual embeddings [N_merged, out_hidden_size].
inline std::vector<float> VisionTowerForward(const Glm5NextVisionGeometry& vg, const VisionTowerWeightsRef& w,
                                             const float* pixels_cthw, int grid_h, int grid_w) {
  if (int(w.blocks.size()) != vg.depth) {
    throw std::invalid_argument("glm5next vision: block count must equal vision_config.depth");
  }
  std::vector<float> hidden = VisionPatchEmbed3D(vg, pixels_cthw, grid_h, grid_w, w.patch_embed_w, w.patch_embed_b);
  for (int l = 0; l < vg.depth; ++l) {
    VisionBlockForward(vg, w.blocks[size_t(l)], grid_h, grid_w, hidden.data());
  }
  return VisionSpatialMergeAndProject(vg, w, hidden.data(), grid_h, grid_w);
}

}  // namespace crucible::glm5next
