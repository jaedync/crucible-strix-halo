// Zero-spill gfx1151 Wave32 HIP vision encoder, aliased GPU workspace, and embedding override scatter
// for NemoChonk Nano (Mistral 5 Nano Pixtral vision tower).
// Reuses kernels::DensePanel BF16 WMMA GEMM for all ViT, patch_merger, and adapter projections.
#pragma once

#include "vision.h"
#include "../../layers/numerics.h"
#include "weights.h"
#include "kernels/panel.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace crucible::nemochonk::gpu {

namespace vision_detail {

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
  return v;
}

__device__ __forceinline__ float WarpMax(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 32));
  return v;
}

// RGB uint8 [H, W, 3] -> normalized BF16-rounded (C, dy, dx) patches -> patch_conv [H_vis, 588] -> [N, H_vis].
// Grid: (ceil(hidden / 8), min(N, 65535)), Block: 256 (8 waves, 1 wave per output channel). SCRATCH=0.
__global__ void __launch_bounds__(256) VisionPatchEmbedKernel(
    const uint8_t* __restrict__ rgb_hwc, const uint16_t* __restrict__ w_bf16,
    int ph, int pw, int hidden, float* __restrict__ out) {
  const int n_patches = ph * pw;
  const int warp = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int o = int(blockIdx.x) * 8 + warp;
  if (o >= hidden) return;

  constexpr int p = kVisionPatch;
  constexpr int p2 = p * p;        // 196
  constexpr int patch_dim = 3 * p2;  // 588
  const int w_px = pw * p;
  const uint16_t* w_row = w_bf16 + size_t(o) * patch_dim;

  for (int tok = int(blockIdx.y); tok < n_patches; tok += int(gridDim.y)) {
    const int gh = tok / pw;
    const int gw = tok - gh * pw;
    float acc = 0.0f;
    for (int k = lane; k < patch_dim; k += 32) {
      const int ch = k / p2;
      const int rem = k - ch * p2;
      const int dy = rem / p;
      const int dx = rem - dy * p;
      const int y = gh * p + dy;
      const int x = gw * p + dx;
      const uint8_t px = rgb_hwc[(size_t(y) * size_t(w_px) + size_t(x)) * 3u + size_t(ch)];
      const float mean = (ch == 0) ? kVisionMean[0] : (ch == 1 ? kVisionMean[1] : kVisionMean[2]);
      const float inv_std = (ch == 0) ? (1.0f / kVisionStd[0])
                                      : (ch == 1 ? (1.0f / kVisionStd[1]) : (1.0f / kVisionStd[2]));
      const float norm = RoundBf((float(px) / 255.0f - mean) * inv_std);
      acc = fmaf(UnpackBf(w_row[k]), norm, acc);
    }
    acc = WarpSum(acc);
    if (lane == 0) out[size_t(tok) * size_t(hidden) + size_t(o)] = RoundBf(acc);
  }
}

// RMSNorm (eps = 1e-5) over [rows, dim], writing BF16-rounded FP32 output.
// x and out may alias for in-place norms (ln_pre, pre_mm_projector_norm), so omit __restrict__ on them.
// Grid: rows, Block: 256. SCRATCH=0.
__global__ void __launch_bounds__(256) VisionRmsNormKernel(
    const float* x, const uint16_t* __restrict__ w_bf16,
    int dim, float* out) {
  const int row = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* src = x + size_t(row) * size_t(dim);
  float* dst = out + size_t(row) * size_t(dim);

  __shared__ float s_red[8];
  float ss = 0.0f;
  for (int i = tid; i < dim; i += 256) {
    const float v = src[i];
    ss = fmaf(v, v, ss);
  }
  ss = WarpSum(ss);
  if (lane == 0) s_red[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
    for (int i = 0; i < 8; ++i) total += s_red[i];
    s_red[0] = rsqrtf(total / float(dim) + kVisionNormEps);
  }
  __syncthreads();
  const float inv = s_red[0];
  for (int i = tid; i < dim; i += 256) {
    dst[i] = RoundBf(src[i] * inv * UnpackBf(w_bf16[i]));
  }
}

// Pixtral 2D interleaved RoPE on Q and K + BF16 rounding of Q, K, V in-place.
// Grid: (N, heads), Block: 64 (1 thread per complex pair for head_dim <= 128). SCRATCH=0.
__global__ void __launch_bounds__(64) Vision2DRopeKernel(
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    int pw, int heads, int head_dim) {
  const int tok = int(blockIdx.x);
  const int h = int(blockIdx.y);
  const int pair = int(threadIdx.x);
  const int half = head_dim >> 1;
  if (pair >= half) return;

  const int quarter = head_dim >> 2;
  const int gh = tok / pw;
  const int gw = tok - gh * pw;
  const bool is_w = pair >= quarter;
  const int j = is_w ? (pair - quarter) : pair;
  const float exp_arg = -float(is_w ? (4 * j + 2) : (4 * j)) / float(head_dim);
  const float angle = float(is_w ? gw : gh) * powf(kVisionRopeTheta, exp_arg);
  float sn, cs;
  __sincosf(angle, &sn, &cs);

  const size_t base = (size_t(tok) * size_t(heads) + size_t(h)) * size_t(head_dim) + size_t(2 * pair);
  const float q0 = RoundBf(q[base]), q1 = RoundBf(q[base + 1]);
  q[base] = RoundBf(q0 * cs - q1 * sn);
  q[base + 1] = RoundBf(q0 * sn + q1 * cs);

  const float k0 = RoundBf(k[base]), k1 = RoundBf(k[base + 1]);
  k[base] = RoundBf(k0 * cs - k1 * sn);
  k[base + 1] = RoundBf(k0 * sn + k1 * cs);

  v[base] = RoundBf(v[base]);
  v[base + 1] = RoundBf(v[base + 1]);
}

// Adapted from engine/layers/kernels/vision.h for non-causal Pixtral hd128 (BF16 WMMA).
// Inputs are already BF16-rounded by Vision2DRopeKernel. Zero pad V tails
// because masked scores alone would not suppress a NaN in the last tile.
// Grid: (padded / 2, heads), Block: 256. SCRATCH=0.
template <bool transpose>
__global__ void __launch_bounds__(256) PackPixtral(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                                   int n, int padded) {
  const int row = int(blockIdx.x) * 2 + (int(threadIdx.x) >> 7);
  const int d = int(threadIdx.x) & 127;
  const int h = int(blockIdx.y);
  const size_t offset = size_t(h) * size_t(padded) * 128u;
  const float x = row < n ? src[(size_t(row) * size_t(gridDim.y) + size_t(h)) * 128u + size_t(d)] : 0.f;
  dst[offset + (transpose ? size_t(d) * size_t(padded) + size_t(row) : size_t(row) * 128u + size_t(d))] =
      uint16_t(__float_as_uint(x) >> 16);
}

using H16 = short __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));

// Non-causal Pixtral attention for head_dim == 128 via BF16 WMMA on gfx1151 Wave32.
// 64 queries per block (4 waves x 16 queries), 32 keys per loop step.
// Scores and online softmax stay in FP32; unnormalized probabilities P in [0, 1] round to BF16 in LDS.
// Grid: (ceil(N / 64), heads), Block: 128 (4 waves). SCRATCH=0.
__global__ void __launch_bounds__(128) PixtralWmmaKernel(const uint16_t* __restrict__ Q,
                                                         const uint16_t* __restrict__ K,
                                                         const uint16_t* __restrict__ Vt, int n, int npad,
                                                         float* __restrict__ out) {
  __shared__ uint16_t pl[4][16][32];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, h = blockIdx.y;
  const int q0 = blockIdx.x * 64 + wave * 16;
  const uint16_t* qh = Q + (size_t)h * npad * 128;
  const uint16_t* kh = K + (size_t)h * npad * 128;
  const uint16_t* vh = Vt + (size_t)h * 128 * npad;
  auto load16 = [](const uint16_t* p) {
    H16 f;
    reinterpret_cast<uint4*>(&f)[0] = reinterpret_cast<const uint4*>(p)[0];
    reinterpret_cast<uint4*>(&f)[1] = reinterpret_cast<const uint4*>(p)[1];
    return f;
  };
  H16 qf[8];
  const int qrow = min(q0 + (lane & 15), npad - 1);
#pragma unroll
  for (int d = 0; d < 8; ++d) qf[d] = load16(qh + (size_t)qrow * 128 + d * 16);
  constexpr float kScale = 0.08838834764831844f * 1.4426950408889634f;  // 128^-0.5 * log2(e)
  F8 o[8] = {};
  float m[8], l[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) { m[i] = -INFINITY; l[i] = 0.f; }
  for (int k0 = 0; k0 < n; k0 += 32) {
    F8 s[2] = {};
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int key = k0 + 16 * t + (lane & 15);
#pragma unroll
      for (int d = 0; d < 8; ++d)
        s[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[d], load16(kh + (size_t)key * 128 + d * 16), s[t]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float a = k0 + (lane & 15) < n ? s[0][i] * kScale : -INFINITY;
      float b = k0 + 16 + (lane & 15) < n ? s[1][i] * kScale : -INFINITY;
      float mx = fmaxf(a, b);
      for (int x = 8; x; x >>= 1) mx = fmaxf(mx, __shfl_xor(mx, x));
      const float next = fmaxf(m[i], mx), alpha = exp2f(m[i] - next);
      m[i] = next;
      a = exp2f(a - next);
      b = exp2f(b - next);
      l[i] = l[i] * alpha + a + b;
#pragma unroll
      for (int d = 0; d < 8; ++d) o[d][i] *= alpha;
      const int prow = 2 * i + (lane >> 4);
      pl[wave][prow][lane & 15] = kernels::format::Bfloat(a);
      pl[wave][prow][16 + (lane & 15)] = kernels::format::Bfloat(b);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      H16 pf;
#pragma unroll
      for (int e = 0; e < 16; ++e) pf[e] = pl[wave][lane & 15][16 * t + e];
      const int key = k0 + 16 * t;
#pragma unroll
      for (int d = 0; d < 8; ++d)
        o[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            pf, load16(vh + (size_t)(d * 16 + (lane & 15)) * npad + key), o[d]);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float total = l[i];
    for (int x = 8; x; x >>= 1) total += __shfl_xor(total, x);
    const int row = q0 + 2 * i + (lane >> 4);
    if (row >= n) continue;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int dim = d * 16 + (lane & 15);
      out[(size_t)row * gridDim.y * 128 + h * 128 + dim] = RoundBf(o[d][i] / total);
    }
  }
}

// Full bidirectional multi-head self-attention for vision patches [N, heads, head_dim] (head_dim <= 128).
// Online softmax with LDS-tiled K/V (8 waves/block = 8 queries/block, 16 K/V rows/tile = 16 KiB LDS).
// Grid: (ceil(N / 8), heads), Block: 256. SCRATCH=0.
__global__ void __launch_bounds__(256) VisionBidirectionalAttnKernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    int n, int heads, int head_dim, float* __restrict__ out) {
  constexpr int kQTile = 8;
  constexpr int kKvTile = 16;
  constexpr int kMaxD = 128;

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = int(blockIdx.y);
  const int t = int(blockIdx.x) * kQTile + warp;
  const int hidden = heads * head_dim;
  const float scale = rsqrtf(float(head_dim));

  float q_reg[4] = {0.f, 0.f, 0.f, 0.f};
  float o_reg[4] = {0.f, 0.f, 0.f, 0.f};
  if (t < n) {
    const float* q_ptr = q + size_t(t) * size_t(hidden) + size_t(h * head_dim);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = lane + c * 32;
      if (d < head_dim) q_reg[c] = q_ptr[d];
    }
  }

  float m_val = -INFINITY;
  float l_val = 0.0f;

  __shared__ float s_k[kKvTile][kMaxD];
  __shared__ float s_v[kKvTile][kMaxD];

  for (int kv_base = 0; kv_base < n; kv_base += kKvTile) {
    const int tile_len = min(kKvTile, n - kv_base);
    // Cooperative load of tile_len * head_dim elements by 256 threads.
    for (int idx = tid; idx < tile_len * head_dim; idx += 256) {
      const int r = idx / head_dim;
      const int d = idx - r * head_dim;
      const size_t off = size_t(kv_base + r) * size_t(hidden) + size_t(h * head_dim + d);
      s_k[r][d] = k[off];
      s_v[r][d] = v[off];
    }
    __syncthreads();

    if (t < n) {
      for (int r = 0; r < tile_len; ++r) {
        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int d = lane + c * 32;
          if (d < head_dim) dot = fmaf(q_reg[c], s_k[r][d], dot);
        }
        dot = WarpSum(dot) * scale;
        const float m_new = fmaxf(m_val, dot);
        const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
        const float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int d = lane + c * 32;
          if (d < head_dim) o_reg[c] = o_reg[c] * alpha + p * s_v[r][d];
        }
        m_val = m_new;
      }
    }
    __syncthreads();
  }

  if (t < n) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float* o_ptr = out + size_t(t) * size_t(hidden) + size_t(h * head_dim);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = lane + c * 32;
      if (d < head_dim) o_ptr[d] = RoundBf(o_reg[c] * inv_l);
    }
  }
}

__global__ void __launch_bounds__(256) VisionResidualAddKernel(
    float* __restrict__ x, const float* __restrict__ delta, size_t n) {
  const size_t i = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
  if (i < n) x[i] = RoundBf(x[i] + RoundBf(delta[i]));
}

__global__ void __launch_bounds__(256) VisionSwiGluKernel(
    float* __restrict__ gate, const float* __restrict__ up, size_t n) {
  const size_t i = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
  if (i < n) {
    const float g = RoundBf(gate[i]);
    const float u = RoundBf(up[i]);
    const float silu = g / (1.0f + expf(-g));
    gate[i] = RoundBf(silu * u);
  }
}

// 2x2 channel-major F.unfold order: dst[mr*gw + mc, d*4 + sr*2 + sc] = src[(2*mr+sr)*pw + (2*mc+sc), d].
// Grid: (n_merged, ceil(hidden / 256)), Block: 256. SCRATCH=0.
__global__ void __launch_bounds__(256) VisionUnfoldMergeKernel(
    const float* __restrict__ src, int pw, int gw, int hidden, float* __restrict__ dst) {
  const int m = int(blockIdx.x);
  const int d = int(blockIdx.y) * 256 + int(threadIdx.x);
  if (d >= hidden) return;
  const int mr = m / gw;
  const int mc = m - mr * gw;
  const size_t p00 = size_t((2 * mr + 0) * pw + (2 * mc + 0)) * size_t(hidden) + size_t(d);
  const size_t p01 = size_t((2 * mr + 0) * pw + (2 * mc + 1)) * size_t(hidden) + size_t(d);
  const size_t p10 = size_t((2 * mr + 1) * pw + (2 * mc + 0)) * size_t(hidden) + size_t(d);
  const size_t p11 = size_t((2 * mr + 1) * pw + (2 * mc + 1)) * size_t(hidden) + size_t(d);
  float* out = dst + size_t(m) * size_t(hidden * 4) + size_t(d * 4);
  out[0] = src[p00];
  out[1] = src[p01];
  out[2] = src[p10];
  out[3] = src[p11];
}

__global__ void __launch_bounds__(256) VisionGeluTanhKernel(float* __restrict__ x, size_t n) {
  const size_t i = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
  if (i < n) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float v = RoundBf(x[i]);
    const float v3 = v * v * v;
    x[i] = RoundBf(0.5f * v * (1.0f + tanhf(kSqrt2OverPi * (v + 0.044715f * v3))));
  }
}

__global__ void __launch_bounds__(256) VisionRoundBfKernel(float* __restrict__ x, size_t n) {
  const size_t i = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
  if (i < n) x[i] = RoundBf(x[i]);
}

// Scatter projected image embeddings [n_overrides, kWidth] into target streams (streams=3) or Teach temp (streams=1).
// Grid: (kWidth / 256, n_overrides), Block: 256. SCRATCH=0.
template <class Storage>
__global__ void __launch_bounds__(256) ScatterEmbedOverridesKernel(
    Storage* __restrict__ dst, const int* __restrict__ local_rows, const float* __restrict__ embeds,
    int streams, int row_shift, int max_rows) {
  const int idx = int(blockIdx.y);
  const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
  const int row = local_rows[idx] - row_shift;
  if (row < 0 || row >= max_rows) return;
  const float val_f = RoundBf(embeds[size_t(idx) * size_t(kWidth) + size_t(col)]);
  Storage val;
  if constexpr (std::is_same_v<Storage, uint16_t>) {
    val = kernels::format::Bfloat(val_f);
  } else {
    val = val_f;
  }
  for (int s = 0; s < streams; ++s) {
    dst[(size_t(row) * size_t(streams) + size_t(s)) * size_t(kWidth) + size_t(col)] = val;
  }
}

}  // namespace vision_detail

// Dedicated aliased GPU scratch arena allocated only when --vision 1 is active.
// Exact size fits within kVisionWorkspaceBytes (528 MiB across 4K..16K pass sizes).
struct VisionGpuWorkspace {
  Buffer arena;
  float* x = nullptr;            // [12100, 2048] = 99.1 MB
  float* buf_h = nullptr;        // [12100, 2048] = 99.1 MB
  float* out = nullptr;          // [3025, 3072]  = 37.2 MB (also sliced override upload staging)
  uint8_t* rgb_u8 = nullptr;     // [1540 * 1540 * 3] = 7.1 MB
  int* override_rows = nullptr;  // [kVisionMaxMergedTokens] = 12.1 KB

  // Aliased phase buffers (max phase = 3 * [12100, 2048] = 297.4 MB):
  // Phase 1 (Attention):
  float* q = nullptr;            // [12100, 2048]
  float* k = nullptr;            // [12100, 2048]
  float* v = nullptr;            // [12100, 2048]
  // Phase 2 (MLP tiled in chunks of kMlpTile rows):
  static constexpr int kMlpTile = 1024;
  float* mlp_gate = nullptr;     // [1024, 6144] = 25.2 MB
  float* mlp_up = nullptr;       // [1024, 6144] = 25.2 MB
  // Phase 3 (Patch merger + adapter):
  float* unfold = nullptr;       // [3025, 8192] = 99.1 MB
  float* merged = nullptr;       // [3025, 2048] = 24.8 MB
  float* adapter_mid = nullptr;  // [3025, 3072] = 37.2 MB

  int adapter_width = 0;
  void Init(int width = kWidth) {
    Require(width >= kWidth && width <= 5632, "invalid vision adapter width");
    if (arena.Data()) {
      Require(width <= adapter_width, "vision workspace width mismatch");
      return;
    }
    adapter_width = width;
    const size_t budget = kVisionWorkspaceBytes + Aligned(size_t(kVisionMaxMergedTokens)*(width-kWidth)*sizeof(float));
    arena.Allocate(budget);
    size_t off = 0;
    auto take = [&](size_t bytes) -> uint8_t* {
      const size_t aligned = Aligned(bytes);
      Require(off + aligned <= budget, "vision GPU workspace overflow");
      uint8_t* p = arena.Data() + off;
      off += aligned;
      return p;
    };
    const size_t nh = size_t(kVisionMaxPatches) * size_t(kVisionHidden);
    x = reinterpret_cast<float*>(take(nh * sizeof(float)));
    buf_h = reinterpret_cast<float*>(take(nh * sizeof(float)));
    // out doubles as sliced prefill override embed staging (up to kVisionMaxMergedTokens per slice).
    const size_t out_floats = size_t(kVisionMaxMergedTokens) * size_t(width);
    out = reinterpret_cast<float*>(take(out_floats * sizeof(float)));
    rgb_u8 = take(size_t(kVisionMaxImageSize) * size_t(kVisionMaxImageSize) * 3u);
    override_rows = reinterpret_cast<int*>(take(size_t(kVisionMaxMergedTokens) * sizeof(int)));

    const size_t phase_base = off;
    auto phase_take = [&](size_t& cur, size_t bytes) -> uint8_t* {
      const size_t aligned = Aligned(bytes);
      Require(cur + aligned <= budget, "vision GPU workspace phase overflow");
      uint8_t* p = arena.Data() + cur;
      cur += aligned;
      return p;
    };
    // Phase 1: Q, K, V
    {
      size_t cur = phase_base;
      q = reinterpret_cast<float*>(phase_take(cur, nh * sizeof(float)));
      k = reinterpret_cast<float*>(phase_take(cur, nh * sizeof(float)));
      v = reinterpret_cast<float*>(phase_take(cur, nh * sizeof(float)));
    }
    // Phase 2: MLP gate, up
    {
      size_t cur = phase_base;
      const size_t tile_inner = size_t(kMlpTile) * size_t(kVisionInner) * sizeof(float);
      mlp_gate = reinterpret_cast<float*>(phase_take(cur, tile_inner));
      mlp_up = reinterpret_cast<float*>(phase_take(cur, tile_inner));
    }
    // Phase 3: Patch merger + adapter
    {
      size_t cur = phase_base;
      unfold = reinterpret_cast<float*>(phase_take(cur, size_t(kVisionMaxMergedTokens) * size_t(kVisionHidden * 4) * sizeof(float)));
      merged = reinterpret_cast<float*>(phase_take(cur, size_t(kVisionMaxMergedTokens) * size_t(kVisionHidden) * sizeof(float)));
      adapter_mid = reinterpret_cast<float*>(phase_take(cur, size_t(kVisionMaxMergedTokens) * size_t(width) * sizeof(float)));
    }
  }
};

// Full GPU forward for one NemoChonk Pixtral image.
// Returns host vector of [(height/28)*(width/28) * text_dim] BF16-rounded FP32 embeddings.
inline std::vector<float> GpuEncodeVisionImage(
    const VisionWeightsPlan& w, VisionGpuWorkspace& ws, const uint8_t* rgb_hwc, int height, int width,
    int num_layers = kVisionLayers, int hidden = kVisionHidden, int heads = kVisionHeads,
    int inner = kVisionInner, int text_dim = kWidth) {
  Require(w.loaded && ws.arena.Data() != nullptr, "vision GPU weights or workspace not initialized");
  Require(height >= kVisionUnit && height <= kVisionMaxImageSize && (height % kVisionUnit) == 0 &&
          width >= kVisionUnit && width <= kVisionMaxImageSize && (width % kVisionUnit) == 0,
          "invalid vision image dimensions");
  Require(text_dim > 0 && text_dim <= ws.adapter_width, "vision adapter exceeds workspace");
  Require(hidden % 128 == 0 && inner % 128 == 0 && text_dim % 128 == 0 && hidden / heads <= 128,
          "unsupported vision geometry for DensePanel");

  const int ph = height / kVisionPatch;
  const int pw = width / kVisionPatch;
  const int n_patches = ph * pw;
  const int head_dim = hidden / heads;
  const int gh = ph / kVisionMerge;
  const int gw = pw / kVisionMerge;
  const int n_merged = gh * gw;

  // 1. Upload RGB u8 and run patch_conv
  Buffer::Upload(ws.rgb_u8, rgb_hwc, size_t(height) * size_t(width) * 3u);
  {
    const dim3 grid((hidden + 7) / 8, std::min(n_patches, 65535));
    vision_detail::VisionPatchEmbedKernel<<<grid, 256>>>(ws.rgb_u8, w.patch_conv, ph, pw, hidden, ws.x);
    HIP_OK(hipGetLastError());
  }

  // 2. ln_pre
  vision_detail::VisionRmsNormKernel<<<n_patches, 256>>>(ws.x, w.ln_pre, hidden, ws.x);
  HIP_OK(hipGetLastError());

  // 3. ViT transformer layers
  // BF16 probability rounding changes the reduction. CRUCIBLE_EXACT=1 and images under 64 patches keep the original path.
  const bool use_wmma = !NumericsExact() && head_dim == 128 && n_patches >= 64;
  const size_t x_elems = size_t(n_patches) * size_t(hidden);
  for (int l = 0; l < num_layers; ++l) {
    const auto& lw = w.layers[l];
    vision_detail::VisionRmsNormKernel<<<n_patches, 256>>>(ws.x, lw.attention_norm, hidden, ws.buf_h);
    HIP_OK(hipGetLastError());

    HIP_OK(kernels::DensePanel(lw.wq, ws.buf_h, ws.q, n_patches, hidden, hidden, hidden, nullptr));
    HIP_OK(kernels::DensePanel(lw.wk, ws.buf_h, ws.k, n_patches, hidden, hidden, hidden, nullptr));
    HIP_OK(kernels::DensePanel(lw.wv, ws.buf_h, ws.v, n_patches, hidden, hidden, hidden, nullptr));

    vision_detail::Vision2DRopeKernel<<<dim3(n_patches, heads), 64>>>(ws.q, ws.k, ws.v, pw, heads, head_dim);
    HIP_OK(hipGetLastError());

    float* attention = ws.buf_h;
    if (use_wmma) {
      // Recycle each FP32 buffer only after its last read on this stream.
      // padded <= 2*n_patches, so the existing arena holds each BF16 panel.
      const int padded = (n_patches + 31) & ~31;
      const dim3 grid(padded / 2, heads);
      auto* q = reinterpret_cast<uint16_t*>(ws.buf_h);
      auto* k = reinterpret_cast<uint16_t*>(ws.q);
      auto* vt = reinterpret_cast<uint16_t*>(ws.k);
      vision_detail::PackPixtral<false><<<grid, 256>>>(ws.q, q, n_patches, padded);
      HIP_OK(hipGetLastError());
      vision_detail::PackPixtral<false><<<grid, 256>>>(ws.k, k, n_patches, padded);
      HIP_OK(hipGetLastError());
      vision_detail::PackPixtral<true><<<grid, 256>>>(ws.v, vt, n_patches, padded);
      HIP_OK(hipGetLastError());
      attention = ws.v;
      vision_detail::PixtralWmmaKernel<<<dim3((n_patches + 63) / 64, heads), 128>>>(
          q, k, vt, n_patches, padded, attention);
    } else {
      vision_detail::VisionBidirectionalAttnKernel<<<dim3((n_patches + 7) / 8, heads), 256>>>(
          ws.q, ws.k, ws.v, n_patches, heads, head_dim, attention);
    }
    HIP_OK(hipGetLastError());

    // wo writes into ws.q (disjoint from attention and ws.x) then residual-adds into ws.x.
    HIP_OK(kernels::DensePanel(lw.wo, attention, ws.q, n_patches, hidden, hidden, hidden, nullptr));
    vision_detail::VisionResidualAddKernel<<<(x_elems + 255) / 256, 256>>>(ws.x, ws.q, x_elems);
    HIP_OK(hipGetLastError());

    // FFN: tiled in chunks of kMlpTile rows to bound scratch memory
    vision_detail::VisionRmsNormKernel<<<n_patches, 256>>>(ws.x, lw.ffn_norm, hidden, ws.buf_h);
    HIP_OK(hipGetLastError());
    for (int r0 = 0; r0 < n_patches; r0 += VisionGpuWorkspace::kMlpTile) {
      const int rc = std::min(VisionGpuWorkspace::kMlpTile, n_patches - r0);
      const float* in_ptr = ws.buf_h + size_t(r0) * size_t(hidden);
      float* x_ptr = ws.x + size_t(r0) * size_t(hidden);
      HIP_OK(kernels::DensePanel(lw.w1, in_ptr, ws.mlp_gate, rc, inner, hidden, inner, nullptr));
      HIP_OK(kernels::DensePanel(lw.w3, in_ptr, ws.mlp_up, rc, inner, hidden, inner, nullptr));
      const size_t tile_inner = size_t(rc) * size_t(inner);
      vision_detail::VisionSwiGluKernel<<<(tile_inner + 255) / 256, 256>>>(ws.mlp_gate, ws.mlp_up, tile_inner);
      HIP_OK(hipGetLastError());
      // Reuse ws.mlp_up as delta buffer (rc * hidden <= rc * inner).
      HIP_OK(kernels::DensePanel(lw.w2, ws.mlp_gate, ws.mlp_up, rc, hidden, inner, hidden, nullptr));
      const size_t tile_h = size_t(rc) * size_t(hidden);
      vision_detail::VisionResidualAddKernel<<<(tile_h + 255) / 256, 256>>>(x_ptr, ws.mlp_up, tile_h);
      HIP_OK(hipGetLastError());
    }
  }

  // 4. pre_mm_projector_norm BEFORE patch_merger
  vision_detail::VisionRmsNormKernel<<<n_patches, 256>>>(ws.x, w.pre_mm_projector_norm, hidden, ws.x);
  HIP_OK(hipGetLastError());

  // 5. Channel-major 2x2 patch_merger
  vision_detail::VisionUnfoldMergeKernel<<<dim3(n_merged, (hidden + 255) / 256), 256>>>(
      ws.x, pw, gw, hidden, ws.unfold);
  HIP_OK(hipGetLastError());
  HIP_OK(kernels::DensePanel(w.patch_merger, ws.unfold, ws.merged, n_merged, hidden, hidden * 4, hidden, nullptr));
  const size_t merged_elems = size_t(n_merged) * size_t(hidden);
  vision_detail::VisionRoundBfKernel<<<(merged_elems + 255) / 256, 256>>>(ws.merged, merged_elems);
  HIP_OK(hipGetLastError());

  // 6. vision_language_adapter: w_in -> GELU(tanh) -> w_out
  HIP_OK(kernels::DensePanel(w.adapter_w_in, ws.merged, ws.adapter_mid, n_merged, text_dim, hidden, text_dim, nullptr));
  const size_t out_elems = size_t(n_merged) * size_t(text_dim);
  vision_detail::VisionGeluTanhKernel<<<(out_elems + 255) / 256, 256>>>(ws.adapter_mid, out_elems);
  HIP_OK(hipGetLastError());
  HIP_OK(kernels::DensePanel(w.adapter_w_out, ws.adapter_mid, ws.out, n_merged, text_dim, text_dim, text_dim, nullptr));
  vision_detail::VisionRoundBfKernel<<<(out_elems + 255) / 256, 256>>>(ws.out, out_elems);
  HIP_OK(hipGetLastError());

  std::vector<float> host_out(out_elems);
  Buffer::Fetch(host_out.data(), ws.out, out_elems * sizeof(float));
  return host_out;
}

template <class Storage>
inline void ScatterEmbedOverrides(Storage* dst, VisionGpuWorkspace& ws,
                                  std::span<const int> local_rows, std::span<const float> flat_embeds,
                                  int streams, int row_shift, int max_rows) {
  if (local_rows.empty()) return;
  const int count = int(local_rows.size());
  Require(count <= kChunk && flat_embeds.size() == size_t(count) * size_t(kWidth) && max_rows > 0,
          "invalid embed override span");
  for (int off = 0; off < count; off += kVisionMaxMergedTokens) {
    const int slice = std::min(kVisionMaxMergedTokens, count - off);
    Buffer::Upload(ws.override_rows, local_rows.data() + off, size_t(slice) * sizeof(int));
    Buffer::Upload(ws.out, flat_embeds.data() + size_t(off) * size_t(kWidth),
                   size_t(slice) * size_t(kWidth) * sizeof(float));
    vision_detail::ScatterEmbedOverridesKernel<<<dim3(kWidth / 256, slice), 256>>>(
        dst, ws.override_rows, ws.out, streams, row_shift, max_rows);
    HIP_OK(hipGetLastError());
  }
}

}  // namespace crucible::nemochonk::gpu
