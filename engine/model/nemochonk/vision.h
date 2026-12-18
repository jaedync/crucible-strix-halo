// Pixtral / Mistral 5 Nano vision encoder weight plan and pure-host CPU reference.
// Exact contract verified against mistral/Mistral5-NemoChonk-Preview pixtral.py & model.py:
//   patch_conv [2048, 3, 14, 14] -> ln_pre (RMSNorm eps=1e-5)
//   -> 30 ViT layers (RMSNorm, wq/wk/wv + 2D interleaved RoPE theta=10000, bidirectional full attn, wo,
//                     RMSNorm, SwiGLU silu(w1)*w3 -> w2)
//   -> pre_mm_projector_norm (RMSNorm eps=1e-5)
//   -> patch_merger (2x2 channel-major F.unfold [N/4, 2048*4], merging_layer [2048, 8192])
//   -> vision_language_adapter (w_in [3072, 2048] -> GELU(tanh) -> w_out [3072, 3072]).
#pragma once

#include "linear.h"
#include "ops.h"
#include "schema.h"
#include "vision_cache.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace crucible::nemochonk {

struct VisionLayerWeights {
  const uint16_t* attention_norm = nullptr;  // [2048]
  const uint16_t* ffn_norm = nullptr;        // [2048]
  const uint16_t* wq = nullptr;              // [2048, 2048]
  const uint16_t* wk = nullptr;              // [2048, 2048]
  const uint16_t* wv = nullptr;              // [2048, 2048]
  const uint16_t* wo = nullptr;              // [2048, 2048]
  const uint16_t* w1 = nullptr;              // [6144, 2048] (gate)
  const uint16_t* w2 = nullptr;              // [2048, 6144] (down)
  const uint16_t* w3 = nullptr;              // [6144, 2048] (up)
};

struct VisionWeightsPlan {
  bool loaded = false;
  const uint16_t* patch_conv = nullptr;             // [2048, 3, 14, 14] = [2048, 588]
  const uint16_t* ln_pre = nullptr;                 // [2048]
  std::array<VisionLayerWeights, kVisionLayers> layers{};
  const uint16_t* pre_mm_projector_norm = nullptr;  // [2048]
  const uint16_t* patch_merger = nullptr;           // [2048, 8192]
  const uint16_t* adapter_w_in = nullptr;           // [3072, 2048]
  const uint16_t* adapter_w_out = nullptr;          // [3072, 3072]
};

namespace vision_cpu_detail {

inline float GeluTanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float x3 = x * x * x;
  return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x3)));
}

inline float Silu(float x) { return x / (1.0f + std::exp(-x)); }

inline void RmsNormBf16(float* dst, const float* src, const uint16_t* weight, int rows, int dim) {
  for (int r = 0; r < rows; ++r) {
    const float* x = src + size_t(r) * dim;
    float* y = dst + size_t(r) * dim;
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
      const double v = double(x[i]);
      ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(float(ss / double(dim)) + kVisionNormEps);
    for (int i = 0; i < dim; ++i) y[i] = RoundBf(x[i] * inv * UnpackBf(weight[i]));
  }
}

// Pixtral 2D RoPE: interleaved pairs (2*j, 2*j+1).
// First 32 pairs (dims 0..63) rotate by row * theta^(-4*j / 128).
// Second 32 pairs (dims 64..127) rotate by col * theta^(-(4*(j-32) + 2) / 128).
inline void Apply2DRopeInterleaved(float* q, float* k, int ph, int pw, int heads, int head_dim) {
  const int half = head_dim / 2;
  const int quarter = head_dim / 4;
  std::vector<float> freq_h(quarter), freq_w(quarter);
  for (int j = 0; j < quarter; ++j) {
    freq_h[j] = 1.0f / std::pow(kVisionRopeTheta, float(4 * j) / float(head_dim));
    freq_w[j] = 1.0f / std::pow(kVisionRopeTheta, float(4 * j + 2) / float(head_dim));
  }
  const int hidden = heads * head_dim;
  for (int r = 0; r < ph; ++r) {
    for (int c = 0; c < pw; ++c) {
      const int tok = r * pw + c;
      float* q_tok = q + size_t(tok) * hidden;
      float* k_tok = k + size_t(tok) * hidden;
      for (int pair = 0; pair < half; ++pair) {
        const float angle = (pair < quarter) ? float(r) * freq_h[pair] : float(c) * freq_w[pair - quarter];
        const float cs = std::cos(angle);
        const float sn = std::sin(angle);
        const int i0 = 2 * pair;
        const int i1 = 2 * pair + 1;
        for (int h = 0; h < heads; ++h) {
          float* qh = q_tok + h * head_dim;
          float* kh = k_tok + h * head_dim;
          const float q0 = qh[i0], q1 = qh[i1];
          qh[i0] = RoundBf(q0 * cs - q1 * sn);
          qh[i1] = RoundBf(q0 * sn + q1 * cs);
          const float k0 = kh[i0], k1 = kh[i1];
          kh[i0] = RoundBf(k0 * cs - k1 * sn);
          kh[i1] = RoundBf(k0 * sn + k1 * cs);
        }
      }
    }
  }
}

}  // namespace vision_cpu_detail

// Pure CPU reference for NemoChonk Pixtral vision tower + patch_merger + adapter.
// Parameterized by num_layers/hidden/heads/inner/text_dim so small unit tests run quickly on CPU.
inline std::vector<float> CpuEncodeVisionImage(
    const VisionWeightsPlan& w, const uint8_t* rgb_hwc, int height, int width,
    int num_layers = kVisionLayers, int hidden = kVisionHidden, int heads = kVisionHeads,
    int inner = kVisionInner, int text_dim = kWidth) {
  if (!w.loaded) throw std::runtime_error("NemoChonk: vision weights are not loaded");
  if (height < kVisionUnit || width < kVisionUnit || height % kVisionUnit != 0 || width % kVisionUnit != 0)
    throw std::runtime_error("NemoChonk: invalid vision image dimensions");
  const int ph = height / kVisionPatch;
  const int pw = width / kVisionPatch;
  const int n_patches = ph * pw;
  const int head_dim = hidden / heads;
  const int patch_dim = 3 * kVisionPatch * kVisionPatch;  // 588
  const int gh = ph / kVisionMerge;
  const int gw = pw / kVisionMerge;
  const int n_merged = gh * gw;

  // 1. Pack normalized patches in (C, dy, dx) order, rounded to BF16 before patch_conv.
  std::vector<float> patches(size_t(n_patches) * patch_dim);
  for (int r = 0; r < ph; ++r) {
    for (int c = 0; c < pw; ++c) {
      float* dst = patches.data() + size_t(r * pw + c) * patch_dim;
      for (int ch = 0; ch < 3; ++ch) {
        const float mean = kVisionMean[ch], inv_std = 1.0f / kVisionStd[ch];
        for (int dy = 0; dy < kVisionPatch; ++dy) {
          const int y = r * kVisionPatch + dy;
          for (int dx = 0; dx < kVisionPatch; ++dx) {
            const int x = c * kVisionPatch + dx;
            const uint8_t px = rgb_hwc[(size_t(y) * size_t(width) + size_t(x)) * 3u + size_t(ch)];
            const float norm = (float(px) / 255.0f - mean) * inv_std;
            dst[(ch * kVisionPatch + dy) * kVisionPatch + dx] = RoundBf(norm);
          }
        }
      }
    }
  }

  std::vector<float> x(size_t(n_patches) * hidden);
  std::vector<float> buf(size_t(n_patches) * hidden);
  cpu_linear(x.data(), patches.data(), w.patch_conv, nullptr, n_patches, hidden, patch_dim);
  for (float& v : x) v = RoundBf(v);

  // 2. ln_pre (RMSNorm eps=1e-5)
  vision_cpu_detail::RmsNormBf16(x.data(), x.data(), w.ln_pre, n_patches, hidden);

  // 3. ViT transformer layers
  std::vector<float> q(size_t(n_patches) * hidden);
  std::vector<float> k(size_t(n_patches) * hidden);
  std::vector<float> v(size_t(n_patches) * hidden);
  std::vector<float> attn_out(size_t(n_patches) * hidden);
  std::vector<float> gate(size_t(n_patches) * inner);
  std::vector<float> up(size_t(n_patches) * inner);
  std::vector<float> scores(static_cast<size_t>(n_patches));
  const float scale = 1.0f / std::sqrt(float(head_dim));

  for (int l = 0; l < num_layers; ++l) {
    const auto& lw = w.layers[l];
    vision_cpu_detail::RmsNormBf16(buf.data(), x.data(), lw.attention_norm, n_patches, hidden);
    cpu_linear(q.data(), buf.data(), lw.wq, nullptr, n_patches, hidden, hidden);
    cpu_linear(k.data(), buf.data(), lw.wk, nullptr, n_patches, hidden, hidden);
    cpu_linear(v.data(), buf.data(), lw.wv, nullptr, n_patches, hidden, hidden);
    for (float& val : q) val = RoundBf(val);
    for (float& val : k) val = RoundBf(val);
    for (float& val : v) val = RoundBf(val);

    vision_cpu_detail::Apply2DRopeInterleaved(q.data(), k.data(), ph, pw, heads, head_dim);

    // Bidirectional full self-attention over all n_patches.
    for (int h = 0; h < heads; ++h) {
      for (int qi = 0; qi < n_patches; ++qi) {
        const float* q_ptr = q.data() + size_t(qi) * hidden + h * head_dim;
        float max_s = -std::numeric_limits<float>::infinity();
        for (int ki = 0; ki < n_patches; ++ki) {
          const float* k_ptr = k.data() + size_t(ki) * hidden + h * head_dim;
          double dot = 0.0;
          for (int d = 0; d < head_dim; ++d) dot += double(q_ptr[d]) * double(k_ptr[d]);
          const float s = float(dot) * scale;
          scores[ki] = s;
          if (s > max_s) max_s = s;
        }
        double denom = 0.0;
        for (int ki = 0; ki < n_patches; ++ki) {
          scores[ki] = std::exp(scores[ki] - max_s);
          denom += double(scores[ki]);
        }
        const float inv_denom = float(1.0 / denom);
        float* o_ptr = attn_out.data() + size_t(qi) * hidden + h * head_dim;
        for (int d = 0; d < head_dim; ++d) {
          double acc = 0.0;
          for (int ki = 0; ki < n_patches; ++ki) {
            const float* v_ptr = v.data() + size_t(ki) * hidden + h * head_dim;
            acc += double(scores[ki] * inv_denom) * double(v_ptr[d]);
          }
          o_ptr[d] = RoundBf(float(acc));
        }
      }
    }

    cpu_linear(buf.data(), attn_out.data(), lw.wo, nullptr, n_patches, hidden, hidden);
    for (size_t i = 0; i < x.size(); ++i) x[i] = RoundBf(x[i] + RoundBf(buf[i]));

    vision_cpu_detail::RmsNormBf16(buf.data(), x.data(), lw.ffn_norm, n_patches, hidden);
    cpu_linear(gate.data(), buf.data(), lw.w1, nullptr, n_patches, inner, hidden);
    cpu_linear(up.data(), buf.data(), lw.w3, nullptr, n_patches, inner, hidden);
    for (size_t i = 0; i < gate.size(); ++i) {
      const float g = vision_cpu_detail::Silu(RoundBf(gate[i]));
      gate[i] = RoundBf(g * RoundBf(up[i]));
    }
    cpu_linear(buf.data(), gate.data(), lw.w2, nullptr, n_patches, hidden, inner);
    for (size_t i = 0; i < x.size(); ++i) x[i] = RoundBf(x[i] + RoundBf(buf[i]));
  }

  // 4. pre_mm_projector_norm (RMSNorm eps=1e-5, BEFORE patch_merger!)
  vision_cpu_detail::RmsNormBf16(x.data(), x.data(), w.pre_mm_projector_norm, n_patches, hidden);

  // 5. patch_merger: 2x2 channel-major F.unfold order: [mr * gw + mc, d * 4 + sr * 2 + sc]
  const int merge_in = hidden * kVisionMerge * kVisionMerge;
  std::vector<float> unfolded(size_t(n_merged) * merge_in);
  for (int mr = 0; mr < gh; ++mr) {
    for (int mc = 0; mc < gw; ++mc) {
      float* dst = unfolded.data() + size_t(mr * gw + mc) * merge_in;
      const float* p00 = x.data() + size_t((2 * mr + 0) * pw + (2 * mc + 0)) * hidden;
      const float* p01 = x.data() + size_t((2 * mr + 0) * pw + (2 * mc + 1)) * hidden;
      const float* p10 = x.data() + size_t((2 * mr + 1) * pw + (2 * mc + 0)) * hidden;
      const float* p11 = x.data() + size_t((2 * mr + 1) * pw + (2 * mc + 1)) * hidden;
      for (int d = 0; d < hidden; ++d) {
        dst[d * 4 + 0] = p00[d];
        dst[d * 4 + 1] = p01[d];
        dst[d * 4 + 2] = p10[d];
        dst[d * 4 + 3] = p11[d];
      }
    }
  }
  std::vector<float> merged(size_t(n_merged) * hidden);
  cpu_linear(merged.data(), unfolded.data(), w.patch_merger, nullptr, n_merged, hidden, merge_in);
  for (float& val : merged) val = RoundBf(val);

  // 6. vision_language_adapter: w_in -> GELU(tanh) -> w_out
  std::vector<float> mid(size_t(n_merged) * text_dim);
  cpu_linear(mid.data(), merged.data(), w.adapter_w_in, nullptr, n_merged, text_dim, hidden);
  for (float& val : mid) val = RoundBf(vision_cpu_detail::GeluTanh(RoundBf(val)));

  std::vector<float> out(size_t(n_merged) * text_dim);
  cpu_linear(out.data(), mid.data(), w.adapter_w_out, nullptr, n_merged, text_dim, text_dim);
  for (float& val : out) val = RoundBf(val);
  return out;
}

}  // namespace crucible::nemochonk
