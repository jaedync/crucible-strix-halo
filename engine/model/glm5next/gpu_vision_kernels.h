// Wave32 gfx1151 HIP kernels for glm5_next_vision (GLM-5.3-Flash multimodal vision tower):
//   - 3D patch embedding (Conv3D patch_size=14, temporal_patch_size=2 -> hidden_size=1024)
//   - Q/K RMSNorm + 2D interleaved RoPE
//   - 2x2 spatial patch merge + LayerNorm + residual add
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace crucible::glm5next {

inline constexpr int kVisionMaxHeadDim = 128;

__device__ __forceinline__ float VisWarpReduceSumF(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
}

// 3D patch embedding: extracts (grid_h * grid_w) patches of [in_channels, temporal_patch, patch_size, patch_size]
// and projects via weight [hidden, patch_dim] + optional bias [hidden] -> out [N, hidden].
// Grid: (ceil(hidden / 8), grid_h * grid_w), Block: 256 threads (8 waves, 1 wave per output channel).
__global__ void __launch_bounds__(256) Glm5NextVisionPatchEmbed3DKernel(
    const float* __restrict__ pixels_cthw, const float* __restrict__ weight_hxp,
    const float* __restrict__ bias_h, int in_channels, int temporal_patch, int patch_size,
    int grid_h, int grid_w, int hidden, float* __restrict__ out_nxh) {
  const int tok = static_cast<int>(blockIdx.y);
  const int n_patches = grid_h * grid_w;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  if (tok >= n_patches || o >= hidden) return;

  const int gh = tok / grid_w;
  const int gw = tok % grid_w;
  const int H_px = grid_h * patch_size;
  const int W_px = grid_w * patch_size;
  const int p2 = patch_size * patch_size;
  const int tp2 = temporal_patch * p2;
  const int patch_dim = in_channels * tp2;
  const float* wrow = weight_hxp + static_cast<size_t>(o) * static_cast<size_t>(patch_dim);

  float acc = 0.0f;
  for (int k = lane; k < patch_dim; k += 32) {
    const int c = k / tp2;
    const int rem1 = k % tp2;
    const int t = rem1 / p2;
    const int rem2 = rem1 % p2;
    const int ph = rem2 / patch_size;
    const int pw = rem2 % patch_size;
    const int y = gh * patch_size + ph;
    const int x = gw * patch_size + pw;
    const size_t pidx =
        ((static_cast<size_t>(c) * static_cast<size_t>(temporal_patch) + static_cast<size_t>(t)) *
             static_cast<size_t>(H_px) +
         static_cast<size_t>(y)) *
            static_cast<size_t>(W_px) +
        static_cast<size_t>(x);
    acc = fmaf(wrow[k], pixels_cthw[pidx], acc);
  }
  acc = VisWarpReduceSumF(acc);
  if (lane == 0) {
    if (bias_h) acc += bias_h[o];
    out_nxh[static_cast<size_t>(tok) * static_cast<size_t>(hidden) + static_cast<size_t>(o)] = acc;
  }
}

// Rearrange CTHW once instead of computing patch coordinates for every output channel.
__global__ void __launch_bounds__(256) Glm5NextVisionUnfoldKernel(
    const float* __restrict__ pixels, int grid_h, int grid_w, int patch, int width, float* __restrict__ rows) {
  const int t = blockIdx.x;
  const int y = (t / grid_w) * patch, x = (t % grid_w) * patch;
  for (int i = threadIdx.x; i < width; i += 256) {
    const int r = i / patch;
    const size_t py = size_t(r / patch) * grid_h * patch + y + r % patch;
    rows[size_t(t) * width + i] = pixels[py * grid_w * patch + x + i % patch];
  }
}

// Splits fused QKV [N, 3*H] into Q, K, V [N, num_heads, head_dim], applies optional Q/K RMSNorm and 2D interleaved RoPE.
// Grid: (N * num_heads) blocks, Block: 64 threads (2 waves, supports head_dim <= 128).
__global__ void __launch_bounds__(64) Glm5NextVisionQkvNorm2DRopeKernel(
    const float* __restrict__ qkv_nx3h, const float* __restrict__ q_norm_hd,
    const float* __restrict__ k_norm_hd, int grid_h, int grid_w, int num_heads, int head_dim,
    float rms_eps, float rope_theta,
    float* __restrict__ out_q_nxhxd, float* __restrict__ out_k_nxhxd, float* __restrict__ out_v_nxhxd,
    int q_norm_per_head = 1, int k_norm_per_head = 1) {
  const int blk = static_cast<int>(blockIdx.x);
  const int N = grid_h * grid_w;
  const int t = blk / num_heads;
  const int h = blk % num_heads;
  if (t >= N || head_dim <= 0 || head_dim > kVisionMaxHeadDim || (head_dim & 3) != 0) return;

  const int H = num_heads * head_dim;
  const int gh = t / grid_w;
  const int gw = t % grid_w;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const float* src = qkv_nx3h + static_cast<size_t>(t) * static_cast<size_t>(3 * H);
  const size_t dst_off =
      (static_cast<size_t>(t) * static_cast<size_t>(num_heads) + static_cast<size_t>(h)) *
      static_cast<size_t>(head_dim);

  __shared__ float s_q[kVisionMaxHeadDim];
  __shared__ float s_k[kVisionMaxHeadDim];
  __shared__ float s_red_q[2];
  __shared__ float s_red_k[2];

  float sq_q = 0.0f;
  float sq_k = 0.0f;
  for (int d = tid; d < head_dim; d += 64) {
    const float qv = src[static_cast<size_t>(h) * head_dim + d];
    const float kv = src[static_cast<size_t>(H) + static_cast<size_t>(h) * head_dim + d];
    const float vv = src[static_cast<size_t>(2 * H) + static_cast<size_t>(h) * head_dim + d];
    s_q[d] = qv;
    s_k[d] = kv;
    out_v_nxhxd[dst_off + d] = vv;
    sq_q += qv * qv;
    sq_k += kv * kv;
  }
  sq_q = VisWarpReduceSumF(sq_q);
  sq_k = VisWarpReduceSumF(sq_k);
  if (lane == 0) {
    s_red_q[warp] = sq_q;
    s_red_k[warp] = sq_k;
  }
  __syncthreads();
  if (tid == 0) {
    const float inv_q = rsqrtf((s_red_q[0] + s_red_q[1]) / float(head_dim) + rms_eps);
    const float inv_k = rsqrtf((s_red_k[0] + s_red_k[1]) / float(head_dim) + rms_eps);
    s_red_q[0] = inv_q;
    s_red_k[0] = inv_k;
  }
  __syncthreads();

  if (q_norm_hd) {
    const float inv_q = s_red_q[0];
    const float* qnw = q_norm_per_head ? q_norm_hd : (q_norm_hd + static_cast<size_t>(h) * static_cast<size_t>(head_dim));
    for (int d = tid; d < head_dim; d += 64) {
      s_q[d] = s_q[d] * inv_q * qnw[d];
    }
  }
  if (k_norm_hd) {
    const float inv_k = s_red_k[0];
    const float* knw = k_norm_per_head ? k_norm_hd : (k_norm_hd + static_cast<size_t>(h) * static_cast<size_t>(head_dim));
    for (int d = tid; d < head_dim; d += 64) {
      s_k[d] = s_k[d] * inv_k * knw[d];
    }
  }
  __syncthreads();

  // 2D axial RoPE matching Glm5NextVisionRotaryEmbedding + apply_rotary_pos_emb_vision (rotate_half):
  //   k in [0..quarter): rotate (k, k+half) by gh*inv_freq[k], and (quarter+k, quarter+k+half) by gw*inv_freq[k].
  const int half = head_dim >> 1;
  const int quarter = head_dim >> 2;
  for (int pair = tid; pair < half; pair += 64) {
    const bool is_w = (pair >= quarter);
    const int k = is_w ? (pair - quarter) : pair;
    const int pos = is_w ? gw : gh;
    const float freq = powf(rope_theta, -float(2 * k) / float(half));
    const float angle = static_cast<float>(pos) * freq;
    float s, c;
    sincosf(angle, &s, &c);

    const int i0 = pair;
    const int i1 = pair + half;
    const float q0 = s_q[i0];
    const float q1 = s_q[i1];
    out_q_nxhxd[dst_off + i0] = q0 * c - q1 * s;
    out_q_nxhxd[dst_off + i1] = q1 * c + q0 * s;

    const float k0 = s_k[i0];
    const float k1 = s_k[i1];
    out_k_nxhxd[dst_off + i0] = k0 * c - k1 * s;
    out_k_nxhxd[dst_off + i1] = k1 * c + k0 * s;
  }
}

// Exact GELU in-place kernel for Glm5NextVisionPatchMerger (modeling_glm5_next.py:860).
// Grid: ceil(N / 256), Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextGeluInplaceKernel(float* __restrict__ data, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i >= n) return;
  const float x = data[i];
  data[i] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

// 2x2 spatial patch merge: gathers [grid_h * grid_w, H] into [(grid_h/m)*(grid_w/m), H * m * m]
// in channel-major [d, dh, dw] order matching PyTorch Conv2d downsample.weight [O, C, dh, dw].
// Grid: (out_h * out_w) blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextVisionSpatialGatherKernel(
    const float* __restrict__ normed_nxh, int grid_h, int grid_w, int merge_size, int hidden,
    float* __restrict__ out_merged) {
  if (grid_h <= 0 || grid_w <= 0 || merge_size <= 0 || hidden <= 0) return;
  const int out_h = grid_h / merge_size;
  const int out_w = grid_w / merge_size;
  const int mtok = static_cast<int>(blockIdx.x);
  if (mtok >= out_h * out_w) return;

  const int mh = mtok / out_w;
  const int mw = mtok % out_w;
  const int m2 = merge_size * merge_size;
  const int merged_w = hidden * m2;
  float* dst = out_merged + static_cast<size_t>(mtok) * static_cast<size_t>(merged_w);

  for (int idx = static_cast<int>(threadIdx.x); idx < merged_w; idx += 256) {
    const int d = idx / m2;
    const int slot = idx % m2;
    const int dh = slot / merge_size;
    const int dw = slot % merge_size;
    const int tok = (mh * merge_size + dh) * grid_w + (mw * merge_size + dw);
    dst[idx] = normed_nxh[static_cast<size_t>(tok) * static_cast<size_t>(hidden) + static_cast<size_t>(d)];
  }
}

// Standard LayerNorm for vision merger.post_projection_norm: [T, dim].
// Grid: T blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextLayerNormKernel(
    const float* __restrict__ x_txd, const float* __restrict__ w_d, const float* __restrict__ b_d,
    int T, int dim, float eps, float* __restrict__ out_txd) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || dim <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* src = x_txd + static_cast<size_t>(t) * static_cast<size_t>(dim);
  float* dst = out_txd + static_cast<size_t>(t) * static_cast<size_t>(dim);

  __shared__ float s_red[8];
  float sum = 0.0f;
  for (int i = tid; i < dim; i += 256) sum += src[i];
  sum = VisWarpReduceSumF(sum);
  if (lane == 0) s_red[warp] = sum;
  __syncthreads();
  if (tid == 0) {
    float s = 0.0f;
    for (int w = 0; w < 8; ++w) s += s_red[w];
    s_red[0] = s / static_cast<float>(dim);
  }
  __syncthreads();
  const float mean = s_red[0];
  // Each wave must read the mean before any wave reuses its slot for variance.
  __syncthreads();

  float var = 0.0f;
  for (int i = tid; i < dim; i += 256) {
    const float diff = src[i] - mean;
    var = fmaf(diff, diff, var);
  }
  var = VisWarpReduceSumF(var);
  if (lane == 0) s_red[warp] = var;
  __syncthreads();
  if (tid == 0) {
    float v = 0.0f;
    for (int w = 0; w < 8; ++w) v += s_red[w];
    s_red[0] = rsqrtf(v / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = s_red[0];
  for (int i = tid; i < dim; i += 256) {
    float y = (src[i] - mean) * inv;
    if (w_d) y *= w_d[i];
    if (b_d) y += b_d[i];
    dst[i] = y;
  }
}

// Elementwise residual addition: dst[i] += src[i].
// Grid: ceil(N / 256), Block: 256.
__global__ void __launch_bounds__(256) Glm5NextAddInplaceKernel(
    float* __restrict__ dst, const float* __restrict__ src, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i < n) dst[i] += src[i];
}

}  // namespace crucible::glm5next
