// Standalone gfx1151 Wave32 HIP kernel translation unit for DeepSeek-V4.1 vision tower and 3x3 aligner.
// Sole TU instantiating Dsv41Vision* and Dsv41ScatterImageEmbedsKernel (zero -fgpu-rdc, zero duplicate HSACO symbols).
// Reuses backbone dense F16/F32 and EXL3 mul1 linear dispatch via RunDsv41DeviceLinearTu in deepseekv41_kernels_tu.hip.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "vision_gpu.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace crucible::deepseekv41 {

namespace {

inline constexpr int kDsv41VisionMaxHeadDim = 128;

inline void CheckVisionLaunch(const char* op) {
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("deepseek_v41 vision hip launch failed (") + op +
                             "): " + hipGetErrorString(err));
  }
}

__device__ __forceinline__ float Dsv41VisRoundBf16(float x) {
  uint32_t bits = __float_as_uint(x);
  const uint32_t exp = bits & 0x7F800000u;
  if (exp == 0x7F800000u) {
    if ((bits & 0x007FFFFFu) != 0u) bits |= 0x00400000u;
    bits &= 0xFFFF0000u;
  } else {
    const uint32_t lsb = (bits >> 16) & 1u;
    bits = (bits + 0x7FFFu + lsb) & 0xFFFF0000u;
  }
  return __uint_as_float(bits);
}

__device__ __forceinline__ double Dsv41VisWarpReduceSumD(double v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
}

// RGB uint8 [H_px, W_px, 3] -> normalized channel-major patches -> linear [H, 3*P*P] + bias -> [N, H].
// Grid: (ceil(H / 8), ClampGridDimY(N_patches)), Block: 256 threads (8 waves, 1 wave per output channel). SCRATCH=0.
__global__ void __launch_bounds__(256) Dsv41VisionPatchEmbedKernel(
    const uint8_t* __restrict__ rgb_hwc, const float* __restrict__ weight_hxp, const float* __restrict__ bias_h,
    int n_vit_h, int n_vit_w, int patch_size, int hidden, int round_bf16, float* __restrict__ out_nxh) {
  const int n_patches = n_vit_h * n_vit_w;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  if (o >= hidden) return;

  const int w_px = n_vit_w * patch_size;
  const int p2 = patch_size * patch_size;
  const int patch_dim = 3 * p2;
  const float* wrow = weight_hxp + static_cast<size_t>(o) * static_cast<size_t>(patch_dim);

  for (int tok = static_cast<int>(blockIdx.y); tok < n_patches; tok += static_cast<int>(gridDim.y)) {
    const int gh = tok / n_vit_w;
    const int gw = tok - gh * n_vit_w;
    double acc = 0.0;
    for (int k = lane; k < patch_dim; k += 32) {
      const int c = k / p2;
      const int rem = k - c * p2;
      const int ph = rem / patch_size;
      const int pw = rem - ph * patch_size;
      const int y = gh * patch_size + ph;
      const int x = gw * patch_size + pw;
      const uint8_t u = rgb_hwc[(static_cast<size_t>(y) * static_cast<size_t>(w_px) + static_cast<size_t>(x)) * 3u +
                                static_cast<size_t>(c)];
      float norm = (static_cast<float>(u) / 255.0f - 0.5f) / 0.5f;
      if (round_bf16) norm = Dsv41VisRoundBf16(norm);
      acc += static_cast<double>(wrow[k]) * static_cast<double>(norm);
    }
    acc = Dsv41VisWarpReduceSumD(acc);
    if (lane == 0) {
      if (bias_h != nullptr) acc += static_cast<double>(bias_h[o]);
      float v = static_cast<float>(acc);
      if (round_bf16) v = Dsv41VisRoundBf16(v);
      out_nxh[static_cast<size_t>(tok) * static_cast<size_t>(hidden) + static_cast<size_t>(o)] = v;
    }
  }
}

// Vision RMSNorm (eps = 1e-6) over [rows, dim]. Grid: rows blocks, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Dsv41VisionRmsNormKernel(
    const float* __restrict__ x, const float* __restrict__ w, int rows, int dim, float eps, int round_bf16,
    float* __restrict__ out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows || dim <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* src = x + static_cast<size_t>(row) * static_cast<size_t>(dim);
  float* dst = out + static_cast<size_t>(row) * static_cast<size_t>(dim);

  __shared__ double s_red[8];
  double sum_sq = 0.0;
  for (int i = tid; i < dim; i += 256) {
    const double v = static_cast<double>(src[i]);
    sum_sq += v * v;
  }
  sum_sq = Dsv41VisWarpReduceSumD(sum_sq);
  if (lane == 0) s_red[warp] = sum_sq;
  __syncthreads();
  if (tid == 0) {
    double total = 0.0;
    for (int i = 0; i < 8; ++i) total += s_red[i];
    s_red[0] = 1.0 / sqrt(static_cast<double>(static_cast<float>(total / static_cast<double>(dim)) + eps));
  }
  __syncthreads();
  const float rstd = static_cast<float>(s_red[0]);
  for (int i = tid; i < dim; i += 256) {
    float v = src[i] * rstd * w[i];
    if (round_bf16) v = Dsv41VisRoundBf16(v);
    dst[i] = v;
  }
}

// Splits fused QKV [rc, 3*H] or split Q, K, V [rc, H] each, adds optional bias, rounds to BF16, and applies
// 2D axial split-half RoPE (first quarter H, second quarter W) writing into global Q, K, V at [row_offset..].
// Grid: (rc * num_heads) blocks, Block: 64 threads (2 waves, head_dim <= 128). SCRATCH=0.
__global__ void __launch_bounds__(64) Dsv41VisionQkv2DRopeKernel(
    const float* __restrict__ src_a, const float* __restrict__ src_b, const float* __restrict__ src_c,
    const float* __restrict__ bq, const float* __restrict__ bk, const float* __restrict__ bv,
    int qkv_fused, int row_offset, int rc, int grid_w, int num_heads, int head_dim, float rope_theta, int round_bf16,
    float* __restrict__ out_q, float* __restrict__ out_k, float* __restrict__ out_v) {
  const int blk = static_cast<int>(blockIdx.x);
  const int r = blk / num_heads;
  const int h = blk - r * num_heads;
  if (r >= rc || head_dim <= 0 || head_dim > kDsv41VisionMaxHeadDim || (head_dim & 3) != 0) return;

  const int H = num_heads * head_dim;
  const int global_t = row_offset + r;
  const int gh = global_t / grid_w;
  const int gw = global_t - gh * grid_w;
  const int tid = static_cast<int>(threadIdx.x);

  const float* q_in = nullptr;
  const float* k_in = nullptr;
  const float* v_in = nullptr;
  if (qkv_fused) {
    const float* row_base = src_a + static_cast<size_t>(r) * static_cast<size_t>(3 * H);
    q_in = row_base + static_cast<size_t>(h * head_dim);
    k_in = row_base + static_cast<size_t>(H + h * head_dim);
    v_in = row_base + static_cast<size_t>(2 * H + h * head_dim);
  } else {
    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(H) + static_cast<size_t>(h * head_dim);
    q_in = src_a + off;
    k_in = src_b + off;
    v_in = src_c + off;
  }

  const size_t dst_off =
      (static_cast<size_t>(global_t) * static_cast<size_t>(num_heads) + static_cast<size_t>(h)) *
      static_cast<size_t>(head_dim);

  __shared__ float s_q[kDsv41VisionMaxHeadDim];
  __shared__ float s_k[kDsv41VisionMaxHeadDim];

  const int h_off = h * head_dim;
  for (int d = tid; d < head_dim; d += 64) {
    float qv = q_in[d] + (bq ? bq[h_off + d] : 0.0f);
    float kv = k_in[d] + (bk ? bk[h_off + d] : 0.0f);
    float vv = v_in[d] + (bv ? bv[h_off + d] : 0.0f);
    if (round_bf16) {
      qv = Dsv41VisRoundBf16(qv);
      kv = Dsv41VisRoundBf16(kv);
      vv = Dsv41VisRoundBf16(vv);
    }
    s_q[d] = qv;
    s_k[d] = kv;
    out_v[dst_off + static_cast<size_t>(d)] = vv;
  }
  __syncthreads();

  const int half = head_dim >> 1;
  const int quarter = head_dim >> 2;
  const double log_theta = log(static_cast<double>(rope_theta));
  for (int pair = tid; pair < half; pair += 64) {
    const bool is_w = (pair >= quarter);
    const int k = is_w ? (pair - quarter) : pair;
    const int pos = is_w ? gw : gh;
    const double inv_freq = exp(-log_theta * (static_cast<double>(2 * k) / static_cast<double>(half)));
    const double angle = static_cast<double>(pos) * inv_freq;
    const double c = cos(angle);
    const double s = sin(angle);

    const int i0 = pair;
    const int i1 = pair + half;
    const double q0 = static_cast<double>(s_q[i0]);
    const double q1 = static_cast<double>(s_q[i1]);
    float oq0 = static_cast<float>(q0 * c - q1 * s);
    float oq1 = static_cast<float>(q1 * c + q0 * s);
    const double k0 = static_cast<double>(s_k[i0]);
    const double k1 = static_cast<double>(s_k[i1]);
    float ok0 = static_cast<float>(k0 * c - k1 * s);
    float ok1 = static_cast<float>(k1 * c + k0 * s);
    if (round_bf16) {
      oq0 = Dsv41VisRoundBf16(oq0);
      oq1 = Dsv41VisRoundBf16(oq1);
      ok0 = Dsv41VisRoundBf16(ok0);
      ok1 = Dsv41VisRoundBf16(ok1);
    }
    out_q[dst_off + static_cast<size_t>(i0)] = oq0;
    out_q[dst_off + static_cast<size_t>(i1)] = oq1;
    out_k[dst_off + static_cast<size_t>(i0)] = ok0;
    out_k[dst_off + static_cast<size_t>(i1)] = ok1;
  }
}

// Full bidirectional multi-head self-attention for vision patches [N, num_heads, head_dim].
// LDS-tiled Wave32 online FP64 softmax (8 queries/block x 16 K/V rows in 16 KiB LDS; head_dim <= 128).
// Grid: (ceil(N / 8), num_heads), Block: 256 threads (8 waves, 1 wave per query token). SCRATCH=0.
__global__ void __launch_bounds__(256) Dsv41VisionBidirectionalAttnKernel(
    const float* __restrict__ q_nxhxd, const float* __restrict__ k_nxhxd, const float* __restrict__ v_nxhxd,
    int N, int num_heads, int head_dim, int round_bf16, float* __restrict__ out_nxhxd) {
  constexpr int kQTile = 8;
  constexpr int kKvTile = 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.y);
  const int t = static_cast<int>(blockIdx.x) * kQTile + warp;
  if (h >= num_heads || head_dim <= 0 || head_dim > kDsv41VisionMaxHeadDim) return;

  const double scale = 1.0 / sqrt(static_cast<double>(head_dim));
  const int n_chunks = (head_dim + 31) >> 5;  // <= 4 for head_dim <= 128
  const size_t q_off =
      (static_cast<size_t>(t) * static_cast<size_t>(num_heads) + static_cast<size_t>(h)) *
      static_cast<size_t>(head_dim);

  __shared__ float s_k[kKvTile][kDsv41VisionMaxHeadDim];
  __shared__ float s_v[kKvTile][kDsv41VisionMaxHeadDim];

  float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  double acc_reg[4] = {0.0, 0.0, 0.0, 0.0};
  if (t < N) {
    for (int c = 0; c < n_chunks; ++c) {
      const int d = (c << 5) + lane;
      if (d < head_dim) q_reg[c] = q_nxhxd[q_off + static_cast<size_t>(d)];
    }
  }
  double m_prev = -1e300;
  double l_prev = 0.0;

  for (int s0 = 0; s0 < N; s0 += kKvTile) {
    const int s_count = (s0 + kKvTile <= N) ? kKvTile : (N - s0);
    const int total_elems = s_count * head_dim;
    for (int idx = tid; idx < total_elems; idx += 256) {
      const int ks = idx / head_dim;
      const int d = idx - ks * head_dim;
      const size_t kv_off =
          (static_cast<size_t>(s0 + ks) * static_cast<size_t>(num_heads) + static_cast<size_t>(h)) *
          static_cast<size_t>(head_dim) + static_cast<size_t>(d);
      s_k[ks][d] = k_nxhxd[kv_off];
      s_v[ks][d] = v_nxhxd[kv_off];
    }
    __syncthreads();

    if (t < N) {
      for (int ks = 0; ks < s_count; ++ks) {
        double dot = 0.0;
        for (int c = 0; c < n_chunks; ++c) {
          const int d = (c << 5) + lane;
          if (d < head_dim) dot += static_cast<double>(q_reg[c]) * static_cast<double>(s_k[ks][d]);
        }
        dot = Dsv41VisWarpReduceSumD(dot);
        const double score = dot * scale;
        const double m_new = (score > m_prev) ? score : m_prev;
        const double alpha = (l_prev > 0.0) ? exp(m_prev - m_new) : 0.0;
        const double p = exp(score - m_new);
        m_prev = m_new;
        l_prev = l_prev * alpha + p;
        for (int c = 0; c < n_chunks; ++c) {
          const int d = (c << 5) + lane;
          if (d < head_dim) acc_reg[c] = acc_reg[c] * alpha + p * static_cast<double>(s_v[ks][d]);
        }
      }
    }
    __syncthreads();
  }

  if (t < N) {
    const double inv_l = 1.0 / l_prev;
    for (int c = 0; c < n_chunks; ++c) {
      const int d = (c << 5) + lane;
      if (d < head_dim) {
        float v = static_cast<float>(acc_reg[c] * inv_l);
        if (round_bf16) v = Dsv41VisRoundBf16(v);
        out_nxhxd[q_off + static_cast<size_t>(d)] = v;
      }
    }
  }
}

// Residual update: x[r, c] = round(x[r, c] + round(sub[r, c] + bias[c])). Grid-strided on row. SCRATCH=0.
__global__ void __launch_bounds__(256) Dsv41VisionAddBiasResidualKernel(
    float* __restrict__ x, const float* __restrict__ sub, const float* __restrict__ bias, int rows, int dim,
    int round_bf16) {
  const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (col >= dim) return;
  const float b = (bias != nullptr) ? bias[col] : 0.0f;
  for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(col);
    float sv = sub[idx] + b;
    if (round_bf16) sv = Dsv41VisRoundBf16(sv);
    float res = x[idx] + sv;
    if (round_bf16) res = Dsv41VisRoundBf16(res);
    x[idx] = res;
  }
}

// Unclamped SwiGLU for ViT MLP: out[r, i] = silu(gate) * up (NO swiglu_limit). Grid-strided on row. SCRATCH=0.
__global__ void __launch_bounds__(256) Dsv41VisionSwigluKernel(
    const float* __restrict__ gu_or_gate, const float* __restrict__ split_up, int fused, int rows, int inter_dim,
    int round_bf16, float* __restrict__ out) {
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i >= inter_dim) return;
  for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
    float g_val = 0.0f;
    float u_val = 0.0f;
    if (fused) {
      const float* row = gu_or_gate + static_cast<size_t>(r) * static_cast<size_t>(2 * inter_dim);
      g_val = row[i];
      u_val = row[inter_dim + i];
    } else {
      const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(inter_dim) + static_cast<size_t>(i);
      g_val = gu_or_gate[idx];
      u_val = split_up[idx];
    }
    const float silu_g = g_val / (1.0f + expf(-g_val));
    float prod = silu_g * u_val;
    if (round_bf16) prod = Dsv41VisRoundBf16(prod);
    out[static_cast<size_t>(r) * static_cast<size_t>(inter_dim) + static_cast<size_t>(i)] = prod;
  }
}

// Zero-padded r x r channel-major [d, dh, dw] unfold for DeepSeek-V4.1 aligner.
// Grid: (n_llm_h * n_llm_w) blocks, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Dsv41VisionAlignerUnfoldKernel(
    const float* __restrict__ normed_nxh, int n_vit_h, int n_vit_w, int r, int hidden,
    float* __restrict__ out_unfold) {
  const int n_llm_h = (n_vit_h + r - 1) / r;
  const int n_llm_w = (n_vit_w + r - 1) / r;
  const int cell = static_cast<int>(blockIdx.x);
  if (cell >= n_llm_h * n_llm_w) return;
  const int lh = cell / n_llm_w;
  const int lw = cell - lh * n_llm_w;
  const int r2 = r * r;
  const int a_in = hidden * r2;
  float* dst = out_unfold + static_cast<size_t>(cell) * static_cast<size_t>(a_in);
  for (int idx = static_cast<int>(threadIdx.x); idx < a_in; idx += 256) {
    const int d = idx / r2;
    const int slot = idx - d * r2;
    const int dh = slot / r;
    const int dw = slot - dh * r;
    const int vh = lh * r + dh;
    const int vw = lw * r + dw;
    if (vh < n_vit_h && vw < n_vit_w) {
      dst[idx] = normed_nxh[static_cast<size_t>(vh * n_vit_w + vw) * static_cast<size_t>(hidden) + static_cast<size_t>(d)];
    } else {
      dst[idx] = 0.0f;
    }
  }
}

// Exact erf GELU with optional pre-GELU bias add + BF16 rounding (matches Aligner w1 + b1 -> GELU). SCRATCH=0.
__global__ void __launch_bounds__(256) Dsv41VisionBiasGeluInplaceKernel(
    float* __restrict__ data, const float* __restrict__ bias, int rows, int dim, int round_bf16) {
  const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (col >= dim) return;
  const float b = (bias != nullptr) ? bias[col] : 0.0f;
  constexpr double kInvSqrt2 = 0.70710678118654752440;
  for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(col);
    float v = data[idx] + b;
    if (round_bf16) v = Dsv41VisRoundBf16(v);
    const double xd = static_cast<double>(v);
    float g = static_cast<float>(0.5 * xd * (1.0 + erf(xd * kInvSqrt2)));
    if (round_bf16) g = Dsv41VisRoundBf16(g);
    data[idx] = g;
  }
}

// Adds optional bias in-place with optional BF16 rounding (for Aligner w2 + b2). SCRATCH=0.
__global__ void __launch_bounds__(256) Dsv41VisionAddBiasInplaceKernel(
    float* __restrict__ data, const float* __restrict__ bias, int rows, int dim, int round_bf16) {
  const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (col >= dim) return;
  const float b = (bias != nullptr) ? bias[col] : 0.0f;
  for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(col);
    float v = data[idx] + b;
    if (round_bf16) v = Dsv41VisRoundBf16(v);
    data[idx] = v;
  }
}

// Assembles [IMAGE_START] + ([ALIGNED] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END] on device.
// Grid: span_len blocks, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Dsv41VisionAssembleSpanKernel(
    const float* __restrict__ aligned, const float* __restrict__ img_start, const float* __restrict__ img_newline,
    const float* __restrict__ img_end, int n_llm_h, int n_llm_w, int text_dim, int round_bf16,
    float* __restrict__ out_span) {
  const int span_len = n_llm_h * (n_llm_w + 1) + 2;
  const int row = static_cast<int>(blockIdx.x);
  if (row >= span_len) return;

  const float* src = nullptr;
  if (row == 0) {
    src = img_start;
  } else if (row == span_len - 1) {
    src = img_end;
  } else {
    const int inner = row - 1;
    const int stride = n_llm_w + 1;
    const int r = inner / stride;
    const int c = inner - r * stride;
    if (c == n_llm_w) {
      src = img_newline;
    } else {
      src = aligned + static_cast<size_t>(r * n_llm_w + c) * static_cast<size_t>(text_dim);
    }
  }
  float* dst = out_span + static_cast<size_t>(row) * static_cast<size_t>(text_dim);
  for (int d = static_cast<int>(threadIdx.x); d < text_dim; d += 256) {
    float v = src[d];
    if (round_bf16) v = Dsv41VisRoundBf16(v);
    dst[d] = v;
  }
}

// Scatters per-chunk image token embeddings into all HC streams of h_cur right after Dsv41EmbedExpandKernel.
// Grid: n_override blocks, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Dsv41ScatterImageEmbedsKernel(
    const int* __restrict__ d_rows, const float* __restrict__ d_embeds, int n_override, int hc, int dim,
    int round_bf16, float* __restrict__ h_cur) {
  const int k = static_cast<int>(blockIdx.x);
  if (k >= n_override) return;
  const int row = d_rows[k];
  const float* src = d_embeds + static_cast<size_t>(k) * static_cast<size_t>(dim);
  float* dst = h_cur + static_cast<size_t>(row) * static_cast<size_t>(hc * dim);
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    float v = src[d];
    if (round_bf16) v = Dsv41VisRoundBf16(v);
    for (int c = 0; c < hc; ++c) dst[c * dim + d] = v;
  }
}

}  // namespace

void RunDsv41VisionEncodeSpanTu(const Dsv41DeviceVisionWeights& w, Dsv41VisionGpuWorkspace& ws, const uint8_t* rgb_hwc,
                                int height, int width, bool round_bf16, bool exact_mode, float* dst_host_span,
                                hipStream_t stream) {
  if (!w.loaded) throw std::runtime_error("deepseek_v41 vision gpu: vision weights not loaded");
  if (rgb_hwc == nullptr) throw std::invalid_argument("deepseek_v41 vision gpu: null rgb_hwc pointer");
  const DeepseekV41VisionGeometry& vg = w.vg;
  const int p = vg.patch_size;
  if (height <= 0 || width <= 0 || (height % p) != 0 || (width % p) != 0) {
    throw std::invalid_argument("deepseek_v41 vision gpu: image dimensions must be positive multiples of patch_size");
  }
  const int n_vit_h = vg.VitGridH(height);
  const int n_vit_w = vg.VitGridW(width);
  const int N = n_vit_h * n_vit_w;
  const int n_llm_h = vg.LlmGridH(height);
  const int n_llm_w = vg.LlmGridW(width);
  const int n_llm = n_llm_h * n_llm_w;
  const int span_len = vg.NumImageTokens(height, width);
  if (N > ws.max_patches || n_llm > ws.max_llm || span_len > ws.max_tokens) {
    throw std::invalid_argument("deepseek_v41 vision gpu: image exceeds vision workspace capacity");
  }

  const int H = vg.hidden_size;
  const int I = vg.intermediate_size;
  const int NH = vg.num_attention_heads;
  const int HD = vg.HeadDim();
  const int D_txt = w.text_hidden_size;
  const int T_c = std::max(1, ws.tile_rows);
  const int r_bf16 = round_bf16 ? 1 : 0;

  // Phase 0: upload RGB uint8 and run PatchEmbed -> ws.x [N, H].
  const size_t rgb_bytes = static_cast<size_t>(height) * static_cast<size_t>(width) * 3u;
  HIP_OK(hipMemcpyWithStream(ws.rgb_u8, rgb_hwc, rgb_bytes, hipMemcpyHostToDevice, stream));
  hipLaunchKernelGGL(Dsv41VisionPatchEmbedKernel,
                     dim3(static_cast<unsigned>((H + 7) / 8), ClampGridDimY(static_cast<size_t>(N))), dim3(256), 0,
                     stream, ws.rgb_u8, w.patch_embed_w, w.patch_embed_b, n_vit_h, n_vit_w, p, H, r_bf16, ws.x);
  CheckVisionLaunch("PatchEmbed");

  // 32 ViT blocks (or vg.num_hidden_layers).
  for (int l = 0; l < vg.num_hidden_layers; ++l) {
    const Dsv41DeviceVisionBlock& blk = w.blocks[static_cast<size_t>(l)];

    // --- Attention sub-block (Phase 1) ---
    hipLaunchKernelGGL(Dsv41VisionRmsNormKernel, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream,
                       ws.x, blk.attn_norm, N, H, vg.rms_norm_eps, r_bf16, ws.buf_h);
    CheckVisionLaunch("AttnRmsNorm");

    for (int r0 = 0; r0 < N; r0 += T_c) {
      const int rc = std::min(T_c, N - r0);
      const float* in_ptr = ws.buf_h + static_cast<size_t>(r0) * static_cast<size_t>(H);
      if (blk.qkv_fused) {
        RunDsv41DeviceLinearTu(blk.wqkv, in_ptr, rc, /*round_bf16=*/false, exact_mode, ws.exl3_xh, ws.exl3_part,
                               ws.qkv_chunk, stream, ws.exl3_part_cap);
        const float* bq = blk.bqkv ? blk.bqkv : nullptr;
        const float* bk = blk.bqkv ? (blk.bqkv + H) : nullptr;
        const float* bv = blk.bqkv ? (blk.bqkv + 2 * H) : nullptr;
        hipLaunchKernelGGL(Dsv41VisionQkv2DRopeKernel, dim3(static_cast<unsigned>(rc * NH)), dim3(64), 0, stream,
                           ws.qkv_chunk, nullptr, nullptr, bq, bk, bv, 1, r0, rc, n_vit_w, NH, HD, vg.rope_theta,
                           r_bf16, ws.q, ws.k, ws.v);
      } else {
        float* q_tmp = ws.qkv_chunk;
        float* k_tmp = ws.qkv_chunk + static_cast<size_t>(rc) * static_cast<size_t>(H);
        float* v_tmp = ws.qkv_chunk + static_cast<size_t>(2 * rc) * static_cast<size_t>(H);
        RunDsv41DeviceLinearTu(blk.wq, in_ptr, rc, /*round_bf16=*/false, exact_mode, ws.exl3_xh, ws.exl3_part, q_tmp,
                               stream, ws.exl3_part_cap);
        RunDsv41DeviceLinearTu(blk.wk, in_ptr, rc, /*round_bf16=*/false, exact_mode, ws.exl3_xh, ws.exl3_part, k_tmp,
                               stream, ws.exl3_part_cap);
        RunDsv41DeviceLinearTu(blk.wv, in_ptr, rc, /*round_bf16=*/false, exact_mode, ws.exl3_xh, ws.exl3_part, v_tmp,
                               stream, ws.exl3_part_cap);
        hipLaunchKernelGGL(Dsv41VisionQkv2DRopeKernel, dim3(static_cast<unsigned>(rc * NH)), dim3(64), 0, stream,
                           q_tmp, k_tmp, v_tmp, blk.bq, blk.bk, blk.bv, 0, r0, rc, n_vit_w, NH, HD, vg.rope_theta,
                           r_bf16, ws.q, ws.k, ws.v);
      }
      CheckVisionLaunch("Qkv2DRope");
    }

    // Full bidirectional MHA across all N patches -> writes into ws.buf_h [N, H].
    hipLaunchKernelGGL(Dsv41VisionBidirectionalAttnKernel,
                       dim3(static_cast<unsigned>((N + 7) / 8), static_cast<unsigned>(NH)), dim3(256), 0, stream,
                       ws.q, ws.k, ws.v, N, NH, HD, r_bf16, ws.buf_h);
    CheckVisionLaunch("BidirectionalAttn");

    // Output projection wo + bias + residual add into ws.x (chunked by T_c, output staged in ws.q).
    for (int r0 = 0; r0 < N; r0 += T_c) {
      const int rc = std::min(T_c, N - r0);
      const float* in_ptr = ws.buf_h + static_cast<size_t>(r0) * static_cast<size_t>(H);
      float* out_tmp = ws.q;  // Safe to reuse ws.q now that attention is done!
      RunDsv41DeviceLinearTu(blk.wo, in_ptr, rc, /*round_bf16=*/false, exact_mode, ws.exl3_xh, ws.exl3_part, out_tmp,
                             stream, ws.exl3_part_cap);
      hipLaunchKernelGGL(Dsv41VisionAddBiasResidualKernel,
                         dim3(static_cast<unsigned>((H + 255) / 256), ClampGridDimY(static_cast<size_t>(rc))),
                         dim3(256), 0, stream, ws.x + static_cast<size_t>(r0) * static_cast<size_t>(H), out_tmp,
                         blk.bo, rc, H, r_bf16);
      CheckVisionLaunch("WoResidual");
    }

    // --- Unclamped SwiGLU MLP sub-block (Phase 2, 256-row chunked) ---
    hipLaunchKernelGGL(Dsv41VisionRmsNormKernel, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream,
                       ws.x, blk.ffn_norm, N, H, vg.rms_norm_eps, r_bf16, ws.buf_h);
    CheckVisionLaunch("MlpRmsNorm");

    for (int r0 = 0; r0 < N; r0 += T_c) {
      const int rc = std::min(T_c, N - r0);
      const float* in_ptr = ws.buf_h + static_cast<size_t>(r0) * static_cast<size_t>(H);
      if (blk.mlp_fused) {
        RunDsv41DeviceLinearTu(blk.w13, in_ptr, rc, round_bf16, exact_mode, ws.exl3_xh, ws.exl3_part, ws.mlp_gu_chunk,
                               stream, ws.exl3_part_cap);
        hipLaunchKernelGGL(Dsv41VisionSwigluKernel,
                           dim3(static_cast<unsigned>((I + 255) / 256), ClampGridDimY(static_cast<size_t>(rc))),
                           dim3(256), 0, stream, ws.mlp_gu_chunk, nullptr, 1, rc, I, r_bf16, ws.mlp_mid_chunk);
      } else {
        float* g_tmp = ws.mlp_gu_chunk;
        float* u_tmp = ws.mlp_gu_chunk + static_cast<size_t>(rc) * static_cast<size_t>(I);
        RunDsv41DeviceLinearTu(blk.w_gate, in_ptr, rc, round_bf16, exact_mode, ws.exl3_xh, ws.exl3_part, g_tmp, stream,
                               ws.exl3_part_cap);
        RunDsv41DeviceLinearTu(blk.w_up, in_ptr, rc, round_bf16, exact_mode, ws.exl3_xh, ws.exl3_part, u_tmp, stream,
                               ws.exl3_part_cap);
        hipLaunchKernelGGL(Dsv41VisionSwigluKernel,
                           dim3(static_cast<unsigned>((I + 255) / 256), ClampGridDimY(static_cast<size_t>(rc))),
                           dim3(256), 0, stream, g_tmp, u_tmp, 0, rc, I, r_bf16, ws.mlp_mid_chunk);
      }
      CheckVisionLaunch("MlpSwiglu");
      // Reuse ws.mlp_gu_chunk as w2 output buffer (2*I >= H in all configs; safe fallback: buf_h slice!).
      float* w2_tmp = ws.buf_h + static_cast<size_t>(r0) * static_cast<size_t>(H);
      RunDsv41DeviceLinearTu(blk.w2, ws.mlp_mid_chunk, rc, /*round_bf16=*/false, exact_mode, ws.exl3_xh, ws.exl3_part,
                             w2_tmp, stream, ws.exl3_part_cap);
      hipLaunchKernelGGL(Dsv41VisionAddBiasResidualKernel,
                         dim3(static_cast<unsigned>((H + 255) / 256), ClampGridDimY(static_cast<size_t>(rc))),
                         dim3(256), 0, stream, ws.x + static_cast<size_t>(r0) * static_cast<size_t>(H), w2_tmp,
                         nullptr, rc, H, r_bf16);
      CheckVisionLaunch("MlpW2Residual");
    }
  }

  // --- Final ViT RMSNorm + 3x3 Aligner (Phase 3) ---
  hipLaunchKernelGGL(Dsv41VisionRmsNormKernel, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream,
                     ws.x, w.final_norm, N, H, vg.rms_norm_eps, r_bf16, ws.buf_h);
  CheckVisionLaunch("FinalRmsNorm");

  hipLaunchKernelGGL(Dsv41VisionAlignerUnfoldKernel, dim3(static_cast<unsigned>(n_llm)), dim3(256), 0, stream,
                     ws.buf_h, n_vit_h, n_vit_w, vg.downsample_ratio, H, ws.unfold);
  CheckVisionLaunch("AlignerUnfold");

  const int A_in = vg.AlignerInDim();
  for (int r0 = 0; r0 < n_llm; r0 += T_c) {
    const int rc = std::min(T_c, n_llm - r0);
    const float* in_ptr = ws.unfold + static_cast<size_t>(r0) * static_cast<size_t>(A_in);
    float* mid_ptr = ws.al_mid + static_cast<size_t>(r0) * static_cast<size_t>(D_txt);
    RunDsv41DeviceLinearTu(w.aligner_w1, in_ptr, rc, /*round_bf16=*/false, exact_mode, ws.exl3_xh, ws.exl3_part,
                           mid_ptr, stream, ws.exl3_part_cap);
    hipLaunchKernelGGL(Dsv41VisionBiasGeluInplaceKernel,
                       dim3(static_cast<unsigned>((D_txt + 255) / 256), ClampGridDimY(static_cast<size_t>(rc))),
                       dim3(256), 0, stream, mid_ptr, w.aligner_b1, rc, D_txt, r_bf16);
    CheckVisionLaunch("AlignerW1Gelu");
  }

  // Overwrite ws.unfold (size max_llm * A_in >= max_llm * D_txt since A_in=9216 >= 5120, and on tiny 1152 >= 128!)
  // Wait: check if A_in >= D_txt ALWAYS; if not, write into ws.span[0..n_llm) before assembling? No, assemble reads
  // `aligned` while writing `ws.span`! So check A_in >= D_txt OR use ws.x if needed — A_in = H*r^2, and for safety
  // we can reuse ws.al_mid in-place chunk by chunk via a temporary slice inside ws.unfold (A_in >= D_txt for both
  // 9216 >= 5120 and 1152 >= 128, and assert it!).
  if (A_in < D_txt) {
    throw std::invalid_argument("deepseek_v41 vision gpu: aligner_in_dim < text_hidden_size unsupported");
  }
  float* aligned_out = ws.unfold;  // Safe to reuse ws.unfold now that aligner_w1 is complete!
  for (int r0 = 0; r0 < n_llm; r0 += T_c) {
    const int rc = std::min(T_c, n_llm - r0);
    const float* in_ptr = ws.al_mid + static_cast<size_t>(r0) * static_cast<size_t>(D_txt);
    float* out_ptr = aligned_out + static_cast<size_t>(r0) * static_cast<size_t>(D_txt);
    RunDsv41DeviceLinearTu(w.aligner_w2, in_ptr, rc, /*round_bf16=*/false, exact_mode, ws.exl3_xh, ws.exl3_part,
                           out_ptr, stream, ws.exl3_part_cap);
    hipLaunchKernelGGL(Dsv41VisionAddBiasInplaceKernel,
                       dim3(static_cast<unsigned>((D_txt + 255) / 256), ClampGridDimY(static_cast<size_t>(rc))),
                       dim3(256), 0, stream, out_ptr, w.aligner_b2, rc, D_txt, r_bf16);
    CheckVisionLaunch("AlignerW2Bias");
  }

  hipLaunchKernelGGL(Dsv41VisionAssembleSpanKernel, dim3(static_cast<unsigned>(span_len)), dim3(256), 0, stream,
                     aligned_out, w.image_start, w.image_newline, w.image_end, n_llm_h, n_llm_w, D_txt, r_bf16,
                     ws.span);
  CheckVisionLaunch("AssembleSpan");

  if (dst_host_span != nullptr) {
    const size_t span_bytes = static_cast<size_t>(span_len) * static_cast<size_t>(D_txt) * sizeof(float);
    HIP_OK(hipMemcpyWithStream(dst_host_span, ws.span, span_bytes, hipMemcpyDeviceToHost, stream));
  }
}

void LaunchDsv41ScatterImageEmbedsTu(const int* d_rows, const float* d_embeds, int n_override, int hc, int dim,
                                     bool round_bf16, float* h_cur, hipStream_t stream) {
  if (n_override <= 0) return;
  hipLaunchKernelGGL(Dsv41ScatterImageEmbedsKernel, dim3(static_cast<unsigned>(n_override)), dim3(256), 0, stream,
                     d_rows, d_embeds, n_override, hc, dim, round_bf16 ? 1 : 0, h_cur);
  CheckVisionLaunch("ScatterImageEmbeds");
}

const void* Dsv41VisionKernelTableAnchor() noexcept {
  return reinterpret_cast<const void*>(&Dsv41VisionBidirectionalAttnKernel);
}

}  // namespace crucible::deepseekv41
