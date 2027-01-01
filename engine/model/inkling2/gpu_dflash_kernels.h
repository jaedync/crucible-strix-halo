// gfx1151 wave32 HIP kernels for the Inkling 2 Mini DFlash 2 drafter. Every kernel follows the BF16
// materialization points of the host oracle (dflash_cpu_forward.h); only FP32 summation order differs, so
// parity is within one BF16 ulp per stored tensor, and the selector walk is exact given the same lattice.
// Dimensions are runtime arguments (Mini and the synthetic Tiny geometry share one code object); the per-thread
// register arrays are sized by the compile-time maxima below. LDS holds reductions and the shared tiles, no scratch.
//
// Launch plan for one draft step (B = block_size rows, P = B - 1 proposals):
//   context commit (n rows): Linear(fc) -> RmsNorm(hidden_norm) -> per layer
//     Linear(k_proj), Linear(v_proj) -> DFlashCtxKvWriteKernel (k_norm + RoPE + BF16 ring store).
//   block: target embed_norm rows -> RmsNorm(input_norm[0]) -> per layer:
//     Linear(attn_conv_proj) -> ConvPrepare(side 0) -> Linear(q/k/v) -> BlockQkNormRope -> BlockAttn -> Linear(o)
//     -> ConvFinishAddNorm(side 1, post_attention_layernorm) -> Linear(mlp_conv_proj) -> ConvPrepare
//     -> Linear(gate), Linear(up) -> SiluMul -> Linear(down) -> ConvFinishAddNorm(next input_norm or final norm).
//   selector: Linear(unembed BF16, P rows, unpadded_vocab) -> TopKChunk -> TopKMerge -> Linear(hidden_projection)
//     -> Lattice -> Walk (greedy or sampled with q rows).
#pragma once

#include "../../gfx1151/common.h"
#include "dflash_geometry.h"
#include "gpu_attention_wave.h"
#include "../../layers/keyed_noise.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace crucible::inkling2 {

inline constexpr int kDFlashLinRows = 8;      // max rows of DFlashBf16LinearKernel (one draft block)
inline constexpr int kDFlashMaxHidden = 2304;  // 9 values per thread at 256 threads
inline constexpr int kDFlashNormPer = (kDFlashMaxHidden + 255) / 256;
inline constexpr int kDFlashTopKChunks = 32;
inline constexpr int kDFlashMaxRank = 256;

__device__ __forceinline__ float DFlashBlockSum256(float v, float* smem8) {
  v = WaveSum(v);
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) smem8[wave] = v;
  __syncthreads();
  float t = lane < int(blockDim.x >> 5) ? smem8[lane] : 0.0f;
  return WaveSum(t);
}

// out[r][o] = round_bf16(sum_i x[r][i] * W[o][i]) for r < rows <= kDFlashLinRows. One wave per output row,
// 8 waves per block, uint4 loads of 8 BF16 weights. in_dim % 8 == 0.
__global__ void __launch_bounds__(256) DFlashBf16LinearKernel(const float* __restrict__ x, int rows,
                                                              const uint16_t* __restrict__ w, int out_dim, int in_dim,
                                                              float* __restrict__ out, int out_stride) {
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (o >= out_dim) return;
  float acc[kDFlashLinRows];
#pragma unroll
  for (int r = 0; r < kDFlashLinRows; ++r) acc[r] = 0.0f;
  const uint16_t* wr = w + size_t(o) * size_t(in_dim);
  using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
  const __amdgpu_buffer_rsrc_t wr_rsrc =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(wr), short(0), in_dim * 2, 0x31004000);
  for (int i = lane * 8; i < in_dim; i += 256) {
    const U32x4 raw = __builtin_amdgcn_raw_buffer_load_b128(wr_rsrc, uint32_t(i) * 2u, 0, 0);
    const uint4 u = make_uint4(raw[0], raw[1], raw[2], raw[3]);
    float wv[8];
    wv[0] = __uint_as_float(u.x << 16); wv[1] = __uint_as_float(u.x & 0xFFFF0000u);
    wv[2] = __uint_as_float(u.y << 16); wv[3] = __uint_as_float(u.y & 0xFFFF0000u);
    wv[4] = __uint_as_float(u.z << 16); wv[5] = __uint_as_float(u.z & 0xFFFF0000u);
    wv[6] = __uint_as_float(u.w << 16); wv[7] = __uint_as_float(u.w & 0xFFFF0000u);
#pragma unroll
    for (int r = 0; r < kDFlashLinRows; ++r) {
      if (r < rows) {
        const float4 xa = *reinterpret_cast<const float4*>(x + size_t(r) * in_dim + i);
        const float4 xb = *reinterpret_cast<const float4*>(x + size_t(r) * in_dim + i + 4);
        acc[r] = fmaf(xa.x, wv[0], fmaf(xa.y, wv[1], fmaf(xa.z, wv[2], fmaf(xa.w, wv[3], acc[r]))));
        acc[r] = fmaf(xb.x, wv[4], fmaf(xb.y, wv[5], fmaf(xb.z, wv[6], fmaf(xb.w, wv[7], acc[r]))));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kDFlashLinRows; ++r) {
    const float s = WaveSum(acc[r]);
    if (lane == 0 && r < rows) out[size_t(r) * out_stride + o] = DFlashRoundBf16(s);
  }
}

// DFlashBf16LinearKernel with one shared read of x per block: wave w stages 256 columns of rows w, w + 8, ... in LDS
// for all output waves, so R rows also share each weight read. Each wave owns O output rows. The FMA order and the
// wave sum of each output are the same. Grid: (ceil(out_dim / (8 * O)), ceil(rows / R)). in_dim % 8 == 0.
template <int R, int O>
__global__ void __launch_bounds__(256) DFlashBf16LinearSharedKernel(const float* __restrict__ x, int rows_total,
                                                                    const uint16_t* __restrict__ w, int out_dim,
                                                                    int in_dim, float* __restrict__ out) {
  static_assert(R % 8 == 0);
  constexpr int kPerWave = R / 8;
  using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
  using F32x4 = float __attribute__((ext_vector_type(4)));
  __shared__ __align__(16) F32x4 sx[R][64];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int row0 = blockIdx.y * R, rows = min(R, rows_total - row0);
  const int o0 = (blockIdx.x * 8 + wave) * O;
  const __amdgpu_buffer_rsrc_t rsrc = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<uint16_t*>(w + size_t(o0) * size_t(in_dim)), short(0), max(0, min(O, out_dim - o0)) * in_dim * 2,
      0x31004000);
  F32x4 xa[kPerWave]{}, xb[kPerWave]{};
  auto fetch = [&](int i) {
    if (i >= in_dim) return;
#pragma unroll
    for (int j = 0; j < kPerWave; ++j) {
      const int r = wave + 8 * j;
      if (r >= rows) continue;
      const F32x4* xp = reinterpret_cast<const F32x4*>(x + size_t(row0 + r) * in_dim + i);
      xa[j] = xp[0];
      xb[j] = xp[1];
    }
  };
  auto stage = [&]() {
#pragma unroll
    for (int j = 0; j < kPerWave; ++j) {
      sx[wave + 8 * j][lane * 2] = xa[j];
      sx[wave + 8 * j][lane * 2 + 1] = xb[j];
    }
  };
  float acc[O][R]{};
  U32x4 next_w[O];
#pragma unroll
  for (int k = 0; k < O; ++k) {
    next_w[k] = __builtin_amdgcn_raw_buffer_load_b128(rsrc, uint32_t(lane * 16 + k * in_dim * 2), 0, 0);
  }
  fetch(lane * 8);
  stage();
  fetch(lane * 8 + 256);
  __syncthreads();
  for (int base = 0; base < in_dim; base += 256) {
    const int i = base + lane * 8;
    U32x4 raw[O];
#pragma unroll
    for (int k = 0; k < O; ++k) {
      raw[k] = next_w[k];
      if (base + 256 < in_dim) {
        next_w[k] = __builtin_amdgcn_raw_buffer_load_b128(rsrc, uint32_t((i + 256) * 2 + k * in_dim * 2), 0, 0);
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    if (i < in_dim) {
#pragma unroll
      for (int k = 0; k < O; ++k) {
        float wv[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          wv[2 * q] = __uint_as_float(raw[k][q] << 16);
          wv[2 * q + 1] = __uint_as_float(raw[k][q] & 0xFFFF0000u);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
          if (r >= rows) break;
          const F32x4 a = sx[r][lane * 2], b = sx[r][lane * 2 + 1];
          const float t = fmaf(a[0], wv[0], fmaf(a[1], wv[1], fmaf(a[2], wv[2], fmaf(a[3], wv[3], acc[k][r]))));
          acc[k][r] = fmaf(b[0], wv[4], fmaf(b[1], wv[5], fmaf(b[2], wv[6], fmaf(b[3], wv[7], t))));
        }
      }
    }
    if (base + 256 < in_dim) {
      __syncthreads();
      stage();
      fetch(i + 512);
      __syncthreads();
    }
  }
#pragma unroll
  for (int k = 0; k < O; ++k) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float s = WaveSumDpp(acc[k][r]);
      if (lane == 0 && o0 + k < out_dim && r < rows) out[size_t(row0 + r) * out_dim + o0 + k] = DFlashRoundBf16(s);
    }
  }
}

// y[r] = round_bf16(x[r] * rsqrt(mean(x^2) + eps) * w). Grid (rows), 256 threads, d <= kDFlashMaxHidden.
__global__ void __launch_bounds__(256) DFlashRmsNormKernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                           int d, float eps, float* __restrict__ y) {
  __shared__ float smem[8];
  const float* xr = x + size_t(blockIdx.x) * d;
  float ss = 0.0f;
  for (int c = threadIdx.x; c < d; c += 256) ss += xr[c] * xr[c];
  const float inv = rsqrtf(DFlashBlockSum256(ss, smem) / float(d) + eps);
  for (int c = threadIdx.x; c < d; c += 256) {
    y[size_t(blockIdx.x) * d + c] = DFlashRoundBf16(xr[c] * inv * DFlashBf16ToF32(w[c]));
  }
}

// Grouped dynamic conv, one side: y[t][c] = round(sum_{tap<=t} (base[side][tap][c] + round(delta)) * x[t-tap][c]).
// Grid (ceil(d / 256), rows), 256 threads.
__global__ void __launch_bounds__(256) DFlashConvKernel(const float* __restrict__ x, const float* __restrict__ proj,
                                                        const uint16_t* __restrict__ base, int side, int d, int taps,
                                                        int group_size, float* __restrict__ y) {
  const int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  if (c >= d) return;
  const int groups = d / group_size, nc = 2 * taps * groups, grp = c / group_size;
  float acc = 0.0f;
  for (int tap = 0; tap < taps && tap <= t; ++tap) {
    const float delta = DFlashRoundBf16(proj[size_t(t) * nc + side * taps * groups + tap * groups + grp]);
    acc += (DFlashBf16ToF32(base[size_t(side * taps + tap) * d + c]) + delta) * x[size_t(t - tap) * d + c];
  }
  y[size_t(t) * d + c] = DFlashRoundBf16(acc);
}

// Fused side-1 conv + residual add + RMSNorm. Grid (rows - row_begin), 256 threads. Writes residual in place for
// every launched row and y_norm[t - row_begin]. row_begin = 1 on the final norm drops the anchor row.
__global__ void __launch_bounds__(256) DFlashConvFinishAddNormKernel(
    const float* __restrict__ x, const float* __restrict__ proj, const uint16_t* __restrict__ base,
    float* __restrict__ residual, const uint16_t* __restrict__ norm_w, int d, int taps, int group_size, float eps,
    int row_begin, float* __restrict__ y_norm) {
  __shared__ float smem[8];
  const int t = blockIdx.x + row_begin;
  const int groups = d / group_size, nc = 2 * taps * groups;
  float vals[kDFlashNormPer];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kDFlashNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    vals[k] = 0.0f;
    if (c < d) {
      const int grp = c / group_size;
      float acc = 0.0f;
      for (int tap = 0; tap < taps && tap <= t; ++tap) {
        const float delta = DFlashRoundBf16(proj[size_t(t) * nc + taps * groups + tap * groups + grp]);
        acc += (DFlashBf16ToF32(base[size_t(taps + tap) * d + c]) + delta) * x[size_t(t - tap) * d + c];
      }
      const float s = DFlashRoundBf16(DFlashRoundBf16(acc) + residual[size_t(t) * d + c]);
      residual[size_t(t) * d + c] = s;
      vals[k] = s;
      ss += s * s;
    }
  }
  const float inv = rsqrtf(DFlashBlockSum256(ss, smem) / float(d) + eps);
#pragma unroll
  for (int k = 0; k < kDFlashNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    if (c < d) y_norm[size_t(blockIdx.x) * d + c] = DFlashRoundBf16(vals[k] * inv * DFlashBf16ToF32(norm_w[c]));
  }
}

// Per-head RMSNorm + NeoX RoPE on one head vector held as 2 values per thread (head_dim <= 128, 64 threads).
__device__ __forceinline__ void DFlashHeadNormRopeDev(float& a, float& b, bool live, const uint16_t* nw, int i,
                                                      int half, int head_dim, float eps, float theta, int pos,
                                                      float* smem2) {
  float ss = live ? a * a + b * b : 0.0f;
  ss = WaveSum(ss);
  if ((threadIdx.x & 31) == 0) smem2[threadIdx.x >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((smem2[0] + smem2[1]) / float(head_dim) + eps);
  if (!live) return;
  const float na = a * inv * DFlashBf16ToF32(nw[i]);
  const float nb = b * inv * DFlashBf16ToF32(nw[i + half]);
  const float inv_freq = 1.0f / powf(theta, float(2 * i) / float(head_dim));
  const float ang = float(pos) * inv_freq;
  const float cs = cosf(ang), sn = sinf(ang);
  a = na * cs - nb * sn;
  b = nb * cs + na * sn;
}

// In-place q/k norm + RoPE for block rows. Grid (q_heads + kv_heads, rows), 64 threads.
__global__ void __launch_bounds__(64) DFlashBlockQkNormRopeKernel(float* __restrict__ q, float* __restrict__ k,
                                                                  const uint16_t* __restrict__ qn,
                                                                  const uint16_t* __restrict__ kn, int q_heads,
                                                                  int kv_heads, int head_dim, float eps, float theta,
                                                                  int pos) {
  __shared__ float smem[2];
  const int bh = blockIdx.x, r = blockIdx.y, i = threadIdx.x, half = head_dim / 2;
  const bool is_k = bh >= q_heads;
  const int h = is_k ? bh - q_heads : bh;
  float* p = is_k ? k + (size_t(r) * kv_heads + h) * head_dim : q + (size_t(r) * q_heads + h) * head_dim;
  const bool live = i < half;
  float a = live ? p[i] : 0.0f, b = live ? p[i + half] : 0.0f;
  DFlashHeadNormRopeDev(a, b, live, is_k ? kn : qn, i, half, head_dim, eps, theta, pos + r, smem);
  if (live) {
    p[i] = DFlashRoundBf16(a);
    p[i + half] = DFlashRoundBf16(b);
  }
}

// Context K norm + RoPE + BF16 ring store, V BF16 store. Grid (kv_heads, n), 64 threads.
// Ring layout per layer: [window][kv_heads * head_dim].
__global__ void __launch_bounds__(64) DFlashCtxKvWriteKernel(const float* __restrict__ k_in,
                                                             const float* __restrict__ v_in,
                                                             const uint16_t* __restrict__ kn, int kv_heads,
                                                             int head_dim, float eps, float theta, int window,
                                                             int pos0, uint16_t* __restrict__ k_ring,
                                                             uint16_t* __restrict__ v_ring) {
  __shared__ float smem[2];
  // Earlier rows alias retained positions after a wrap. Block order is unspecified.
  if (int(blockIdx.y) < int(gridDim.y) - window) return;
  const int h = blockIdx.x, r = blockIdx.y, i = threadIdx.x, half = head_dim / 2, kvd = kv_heads * head_dim;
  const bool live = i < half;
  const float* kr = k_in + size_t(r) * kvd + size_t(h) * head_dim;
  const float* vr = v_in + size_t(r) * kvd + size_t(h) * head_dim;
  float a = live ? kr[i] : 0.0f, b = live ? kr[i + half] : 0.0f;
  const int pos = pos0 + r;
  DFlashHeadNormRopeDev(a, b, live, kn, i, half, head_dim, eps, theta, pos, smem);
  if (!live) return;
  const size_t off = size_t(pos % window) * kvd + size_t(h) * head_dim;
  k_ring[off + i] = DFlashF32ToBf16(a);
  k_ring[off + i + half] = DFlashF32ToBf16(b);
  v_ring[off + i] = DFlashF32ToBf16(vr[i]);
  v_ring[off + i + half] = DFlashF32ToBf16(vr[i + half]);
}

// kDFlashMaxSlotBatch is defined in dflash_geometry.h.
struct DFlashTapDsts8 {
  float* dst[kDFlashMaxSlotBatch] = {};
};

// Single-launch vectorized scatter of [B, feature_width] FP32 DFlash taps into per-slot deferred ring rows.
// Replaces per-step DFlash fc/k/v projection compute during B>=3 bursts (~2 us vs ~9 ms); null entries skipped.
__global__ void __launch_bounds__(256) DFlashScatterTapsSlotsKernel(
    const float* __restrict__ src_taps, DFlashTapDsts8 dsts, int n_slots, int feat_width) {
  const int b = blockIdx.x;
  if (b >= n_slots || b >= kDFlashMaxSlotBatch) return;
  float* dst = dsts.dst[b];
  if (!dst) return;
  const float* src = src_taps + size_t(b) * size_t(feat_width);
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0;
  if (aligned16 && (feat_width & 3) == 0) {
    const int n4 = feat_width >> 2;
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (int i = threadIdx.x; i < n4; i += 256) d4[i] = s4[i];
  } else {
    for (int i = threadIdx.x; i < feat_width; i += 256) dst[i] = src[i];
  }
}

// Bidirectional sliding-window GQA. Query row r (position pos + r) reads context positions
// [max(pos - ctx_rows, pos + r - window + 1), pos) from the BF16 ring and all block rows (FP32).
// Grid (q_heads, rows), 32 threads; lane owns head_dim / 32 dims (head_dim == 128: 4 dims, float4 Q/O).
__global__ void __launch_bounds__(32) DFlashBlockAttnKernel(const float* __restrict__ q,
                                                            const uint16_t* __restrict__ k_ring,
                                                            const uint16_t* __restrict__ v_ring,
                                                            const float* __restrict__ kb, const float* __restrict__ vb,
                                                            int q_heads, int kv_heads, int head_dim, int rows,
                                                            int window, int pos, int ctx_rows,
                                                            float* __restrict__ out) {
  const int qh = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
  const int kvh = qh / (q_heads / kv_heads), kvd = kv_heads * head_dim;
  const int per = head_dim / 32;  // 1..4
  const float scale = rsqrtf(float(head_dim));
  float qv[4], acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    qv[j] = j < per ? q[(size_t(r) * q_heads + qh) * head_dim + lane * per + j] : 0.0f;
    acc[j] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  auto step = [&](float dot_part, const float* vv) {
    const float s = WaveSum(dot_part) * scale;
    const float m_new = fmaxf(m, s);
    const float alpha = l > 0.0f ? __expf(m - m_new) : 0.0f;
    const float beta = __expf(s - m_new);
    l = fmaf(l, alpha, beta);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], alpha, beta * vv[j]);
    m = m_new;
  };
  const int first = max(pos - ctx_rows, pos + r - window + 1);
  for (int p = first; p < pos; ++p) {
    const size_t off = size_t(p % window) * kvd + size_t(kvh) * head_dim + size_t(lane) * per;
    float d = 0.0f, vv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const bool on = j < per;
      d += on ? qv[j] * DFlashBf16ToF32(k_ring[off + j]) : 0.0f;
      vv[j] = on ? DFlashBf16ToF32(v_ring[off + j]) : 0.0f;
    }
    step(d, vv);
  }
  for (int jrow = 0; jrow < rows; ++jrow) {
    const size_t off = size_t(jrow) * kvd + size_t(kvh) * head_dim + size_t(lane) * per;
    float d = 0.0f, vv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const bool on = j < per;
      d += on ? qv[j] * kb[off + j] : 0.0f;
      vv[j] = on ? vb[off + j] : 0.0f;
    }
    step(d, vv);
  }
  const float inv_l = 1.0f / l;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < per) out[(size_t(r) * q_heads + qh) * head_dim + lane * per + j] = DFlashRoundBf16(acc[j] * inv_l);
  }
}

// Cooperative row + GQA KV-shared bidirectional sliding-window attention.
// Block: 256 threads (8 waves = 8 query rows sharing 16-key BF16 ring tiles and 8-row FP32 block tiles in LDS).
// The ring tiles use two buffers: tile n + 1 loads into registers and then into the free buffer while the waves read
// tile n, with one barrier per tile.
// Each wave owns HeadsPerWave adjacent query heads of the same KV head, matching DFlashBlockAttnKernel bit-for-bit.
template <int HeadsPerWave>
__device__ __forceinline__ void DFlashBlockAttnCoopBody(
    const float* __restrict__ q, const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring,
    const float* __restrict__ kb, const float* __restrict__ vb,
    int q_heads, int kv_heads, int head_dim, int rows, int row_base_global, int r_base, int window,
    int pos, int ctx_rows, int qh_base, float* __restrict__ out) {
  alignas(16) __shared__ union {
    struct { uint16_t k[16][128], v[16][128]; } bf16;
    struct { float k[8][128], v[8][128]; } f32;
  } tiles[2];
  auto& smem = tiles[0];

  const int tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31;
  const int t_tok = tid >> 4, t_seg = tid & 15;
  const int r = r_base + wave;
  const bool row_live = r < rows;
  const int row_g = row_base_global + r;
  const int kvh = qh_base / (q_heads / kv_heads);
  const int kvd = kv_heads * head_dim;
  const int per = head_dim >> 5;  // 1..4
  const int seg = head_dim >> 4;
  const float scale = rsqrtf(float(head_dim));

  float qv[HeadsPerWave][4]{}, acc[HeadsPerWave][4]{};
  float m[HeadsPerWave], l[HeadsPerWave];
#pragma unroll
  for (int h = 0; h < HeadsPerWave; ++h) {
    m[h] = -INFINITY;
    l[h] = 0.0f;
    if (row_live) {
      const float* qp = q + (size_t(row_g) * size_t(q_heads) + size_t(qh_base + h)) * size_t(head_dim) + size_t(lane * per);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < per) qv[h][j] = qp[j];
      }
    }
  }

  auto step_h = [&](int h, float dot_part, const float* vv) {
    const float s = WaveSumDpp(dot_part) * scale;
    const float m_new = fmaxf(m[h], s);
    const float alpha = l[h] > 0.0f ? __expf(m[h] - m_new) : 0.0f;
    const float beta = __expf(s - m_new);
    l[h] = fmaf(l[h], alpha, beta);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[h][j] = fmaf(acc[h][j], alpha, beta * vv[j]);
    m[h] = m_new;
  };

  const int wg_first = max(pos - ctx_rows, pos + r_base - window + 1);
  const int r_first = max(pos - ctx_rows, pos + r - window + 1);
  using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
  U32x4 next_k{}, next_v{};
  auto fetch = [&](int p) {
    if (p >= pos) return;
    const size_t off = size_t(p % window) * size_t(kvd) + size_t(kvh) * size_t(head_dim) + size_t(t_seg * seg);
    const uint32_t* kp = reinterpret_cast<const uint32_t*>(k_ring + off);
    const uint32_t* vp = reinterpret_cast<const uint32_t*>(v_ring + off);
    if (per == 4) {
      next_k = *reinterpret_cast<const U32x4*>(kp);
      next_v = *reinterpret_cast<const U32x4*>(vp);
    } else {
      next_k = {kp[0], per > 1 ? kp[1] : 0u, per > 2 ? kp[2] : 0u, 0u};
      next_v = {vp[0], per > 1 ? vp[1] : 0u, per > 2 ? vp[2] : 0u, 0u};
    }
  };
  auto stage = [&](int buffer) {
    uint32_t* kd = reinterpret_cast<uint32_t*>(&tiles[buffer].bf16.k[t_tok][t_seg * seg]);
    uint32_t* vd = reinterpret_cast<uint32_t*>(&tiles[buffer].bf16.v[t_tok][t_seg * seg]);
    if (per == 4) {
      *reinterpret_cast<U32x4*>(kd) = next_k;
      *reinterpret_cast<U32x4*>(vd) = next_v;
    } else {
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        if (j < per) {
          kd[j] = next_k[j];
          vd[j] = next_v[j];
        }
      }
    }
  };
  fetch(wg_first + t_tok);
  stage(0);
  __syncthreads();
  for (int p0 = wg_first, cur = 0; p0 < pos; p0 += 16, cur ^= 1) {
    const int tile_n = min(16, pos - p0);
    const auto& tile = tiles[cur].bf16;
    fetch(p0 + 16 + t_tok);
    __builtin_amdgcn_sched_barrier(0);
    if (row_live) {
      for (int tk = 0; tk < tile_n; ++tk) {
        if (p0 + tk < r_first) continue;
        float kv[4]{}, vv[4]{};
        if (per == 4) {
          const uint2 kw = *reinterpret_cast<const uint2*>(&tile.k[tk][lane * 4]);
          const uint2 vw = *reinterpret_cast<const uint2*>(&tile.v[tk][lane * 4]);
          kv[0] = __uint_as_float(kw.x << 16);
          kv[1] = __uint_as_float(kw.x & 0xFFFF0000u);
          kv[2] = __uint_as_float(kw.y << 16);
          kv[3] = __uint_as_float(kw.y & 0xFFFF0000u);
          vv[0] = __uint_as_float(vw.x << 16);
          vv[1] = __uint_as_float(vw.x & 0xFFFF0000u);
          vv[2] = __uint_as_float(vw.y << 16);
          vv[3] = __uint_as_float(vw.y & 0xFFFF0000u);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (j < per) {
              kv[j] = DFlashBf16ToF32(tile.k[tk][lane * per + j]);
              vv[j] = DFlashBf16ToF32(tile.v[tk][lane * per + j]);
            }
          }
        }
#pragma unroll
        for (int h = 0; h < HeadsPerWave; ++h) {
          float d = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) d += qv[h][j] * kv[j];
          step_h(h, d, vv);
        }
      }
    }
    // The last read of the other buffer is before the previous barrier.
    if (p0 + 16 < pos) stage(cur ^ 1);
    __syncthreads();
  }

  for (int j0 = 0; j0 < rows; j0 += 8) {
    const int tile_n = min(8, rows - j0);
    if (wave < tile_n) {
      const size_t off = size_t(row_base_global + j0 + wave) * size_t(kvd) + size_t(kvh) * size_t(head_dim) + size_t(lane * per);
      if (per == 4) {
        *reinterpret_cast<float4*>(&smem.f32.k[wave][lane * 4]) = *reinterpret_cast<const float4*>(kb + off);
        *reinterpret_cast<float4*>(&smem.f32.v[wave][lane * 4]) = *reinterpret_cast<const float4*>(vb + off);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (j < per) {
            smem.f32.k[wave][lane * per + j] = kb[off + j];
            smem.f32.v[wave][lane * per + j] = vb[off + j];
          }
        }
      }
    }
    __syncthreads();
    if (row_live) {
      for (int tk = 0; tk < tile_n; ++tk) {
        float kv[4]{}, vv[4]{};
        if (per == 4) {
          const float4 kf = *reinterpret_cast<const float4*>(&smem.f32.k[tk][lane * 4]);
          const float4 vf = *reinterpret_cast<const float4*>(&smem.f32.v[tk][lane * 4]);
          kv[0] = kf.x; kv[1] = kf.y; kv[2] = kf.z; kv[3] = kf.w;
          vv[0] = vf.x; vv[1] = vf.y; vv[2] = vf.z; vv[3] = vf.w;
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (j < per) {
              kv[j] = smem.f32.k[tk][lane * per + j];
              vv[j] = smem.f32.v[tk][lane * per + j];
            }
          }
        }
#pragma unroll
        for (int h = 0; h < HeadsPerWave; ++h) {
          float d = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) d += qv[h][j] * kv[j];
          step_h(h, d, vv);
        }
      }
    }
    __syncthreads();
  }

  if (row_live) {
#pragma unroll
    for (int h = 0; h < HeadsPerWave; ++h) {
      const float inv_l = 1.0f / l[h];
      float* dst = out + (size_t(row_g) * size_t(q_heads) + size_t(qh_base + h)) * size_t(head_dim) + size_t(lane * per);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < per) dst[j] = DFlashRoundBf16(acc[h][j] * inv_l);
      }
    }
  }
}

__global__ void __launch_bounds__(256) DFlashBlockAttnCoopKernel(
    const float* __restrict__ q, const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring,
    const float* __restrict__ kb, const float* __restrict__ vb,
    int q_heads, int kv_heads, int head_dim, int rows, int window, int pos, int ctx_rows,
    float* __restrict__ out) {
  DFlashBlockAttnCoopBody<1>(
      q, k_ring, v_ring, kb, vb, q_heads, kv_heads, head_dim, rows, 0, int(blockIdx.y) * 8,
      window, pos, ctx_rows, int(blockIdx.x), out);
}

inline void LaunchDFlashBlockAttn(
    const float* q, const uint16_t* k_ring, const uint16_t* v_ring, const float* kb, const float* vb,
    int q_heads, int kv_heads, int head_dim, int rows, int window, int pos, int ctx_rows,
    float* out, hipStream_t stream) {
  if (head_dim <= 128 && (head_dim % 32) == 0) {
    // One head per wave gives 32 blocks for 32 query heads, so one draft block reaches most of the CUs.
    DFlashBlockAttnCoopKernel<<<dim3(q_heads, (rows + 7) / 8), 256, 0, stream>>>(
        q, k_ring, v_ring, kb, vb, q_heads, kv_heads, head_dim, rows, window, pos, ctx_rows, out);
    return;
  }
  DFlashBlockAttnKernel<<<dim3(q_heads, rows), 32, 0, stream>>>(
      q, k_ring, v_ring, kb, vb, q_heads, kv_heads, head_dim, rows, window, pos, ctx_rows, out);
}

// gate[i] = round_bf16(silu(gate[i]) * up[i]). Grid ceil(n / 256), 256 threads.
__global__ void __launch_bounds__(256) DFlashSiluMulKernel(float* __restrict__ gate, const float* __restrict__ up,
                                                           int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const float x = gate[i];
  gate[i] = DFlashRoundBf16(x / (1.0f + __expf(-x)) * up[i]);
}

__device__ __forceinline__ bool DFlashBetter(float v, int id, float bv, int bid) {
  return v > bv || (v == bv && (bid < 0 || (id >= 0 && id < bid)));
}

struct DFlashBest {
  float v;
  int id;
};

// Block argmax over 256 threads with (value desc, id asc) order. Returns the winner to every thread.
// Consecutive rounds use different halves of best, so one barrier separates all writes from all reads.
__device__ __forceinline__ void DFlashBlockArgmax(float& v, int& id, DFlashBest (*best)[8], int round) {
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const float ov = __shfl_xor(v, m);
    const int oi = __shfl_xor(id, m);
    if (DFlashBetter(ov, oi, v, id)) v = ov, id = oi;
  }
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  DFlashBest* waves = best[round & 1];
  if (lane == 0) waves[wave] = {v, id};
  __syncthreads();
  v = waves[0].v;
  id = waves[0].id;
#pragma unroll
  for (int w = 1; w < 8; ++w) {
    if (DFlashBetter(waves[w].v, waves[w].id, v, id)) v = waves[w].v, id = waves[w].id;
  }
}

// Stage 1: grid (kDFlashTopKChunks, rows), 256 threads. Top-k of logits[row][chunk] by k argmax passes.
// A thread keeps its best remaining candidate and rescans only after that candidate wins a pass.
// Caches up to 25 floats/thread in registers (covers 204,800 vocab at 32 chunks) for 1 global read instead of k.
// tmp layout [row][chunk][k]. k <= kDFlashMaxTopK, n = unpadded vocab.
__global__ void __launch_bounds__(256) DFlashTopKChunkKernel(const float* __restrict__ logits, int stride, int n,
                                                             int k, int* __restrict__ tmp_ids,
                                                             float* __restrict__ tmp_vals) {
  __shared__ DFlashBest best[2][8];
  const int ch = blockIdx.x, r = blockIdx.y;
  const int chunk = (n + kDFlashTopKChunks - 1) / kDFlashTopKChunks;
  const int begin = ch * chunk, end = min(n, begin + chunk);
  const float* row = logits + size_t(r) * stride;
  constexpr int kRegCap = 25;
  const int span = end - begin;
  const bool use_reg = span <= kRegCap * 256;
  float rvals[kRegCap];
  if (use_reg) {
#pragma unroll
    for (int t = 0; t < kRegCap; ++t) {
      const int i = begin + t * 256 + int(threadIdx.x);
      rvals[t] = (i < end) ? row[i] : -INFINITY;
    }
  }
  float prev_v = INFINITY;
  int prev_id = -1;
  float bv = -INFINITY;
  int bid = -1;
  bool scan = true;
  for (int j = 0; j < k; ++j) {
    if (scan) {
      bv = -INFINITY;
      bid = -1;
      auto offer = [&](float v, int i) {
        const bool after = prev_id < 0 || v < prev_v || (v == prev_v && i > prev_id);
        if (after && DFlashBetter(v, i, bv, bid)) bv = v, bid = i;
      };
      if (use_reg) {
#pragma unroll
        for (int t = 0; t < kRegCap; ++t) {
          const int i = begin + t * 256 + int(threadIdx.x);
          if (i < end) offer(rvals[t], i);
        }
      } else {
        for (int i = begin + int(threadIdx.x); i < end; i += 256) offer(row[i], i);
      }
    }
    prev_v = bv;
    prev_id = bid;
    DFlashBlockArgmax(prev_v, prev_id, best, j);
    if (threadIdx.x == 0) {
      const size_t o = (size_t(r) * kDFlashTopKChunks + ch) * k + j;
      tmp_ids[o] = prev_id;
      tmp_vals[o] = prev_id >= 0 ? prev_v : -INFINITY;
    }
    scan = bid >= 0 && bid == prev_id;
  }
}

// Stage 2: grid (rows), 256 threads. Merges kDFlashTopKChunks * k candidates into the final sorted top-k.
__global__ void __launch_bounds__(256) DFlashTopKMergeKernel(const int* __restrict__ tmp_ids,
                                                             const float* __restrict__ tmp_vals, int k,
                                                             int* __restrict__ cand_ids, float* __restrict__ unary) {
  __shared__ DFlashBest best[2][8];
  const int r = blockIdx.x, m = kDFlashTopKChunks * k;
  const int* ids = tmp_ids + size_t(r) * m;
  const float* vals = tmp_vals + size_t(r) * m;
  float prev_v = INFINITY;
  int prev_id = -1;
  bool have_prev = false;
  for (int j = 0; j < k; ++j) {
    float bv = -INFINITY;
    int bid = -1;
    for (int i = threadIdx.x; i < m && (!have_prev || prev_id >= 0); i += 256) {
      const int id = ids[i];
      const float v = vals[i];
      if (id < 0) continue;
      const bool after = !have_prev || v < prev_v || (v == prev_v && id > prev_id);
      if (after && DFlashBetter(v, id, bv, bid)) bv = v, bid = id;
    }
    DFlashBlockArgmax(bv, bid, best, j);
    if (threadIdx.x == 0) {
      cand_ids[r * k + j] = bid >= 0 ? bid : 0;
      unary[r * k + j] = bid >= 0 ? bv : -INFINITY;
    }
    prev_v = bv;
    prev_id = bid;
    have_prev = true;
  }
}

// Lattice: grid (k predecessors, rows), 256 threads (rank <= 256).
// scores[e][p][c] = cap * tanh((unary[e][c] + round(sum_r round(A[pred][r] * h[e][r]) * B[cand[e][c]][r])) / cap).
__global__ void __launch_bounds__(256) DFlashLatticeKernel(const uint16_t* __restrict__ pred_cb,
                                                           const uint16_t* __restrict__ succ_cb,
                                                           const float* __restrict__ hproj,
                                                           const int* __restrict__ cand_ids,
                                                           const float* __restrict__ unary, int anchor, int k,
                                                           int rank, float cap, float* __restrict__ scores) {
  __shared__ float smem[8];
  const int p = blockIdx.x, e = blockIdx.y, t = threadIdx.x;
  const int pred_raw = e == 0 ? anchor : cand_ids[(e - 1) * k + p];
  const int pred = pred_raw >= 0 ? pred_raw : 0;
  const float ph = t < rank ? DFlashRoundBf16(DFlashBf16ToF32(pred_cb[size_t(pred) * rank + t]) *
                                              hproj[size_t(e) * rank + t])
                            : 0.0f;
  for (int c = 0; c < k; ++c) {
    const int cid_raw = cand_ids[e * k + c];
    const int cid = cid_raw >= 0 ? cid_raw : 0;
    const float part = t < rank ? ph * DFlashBf16ToF32(succ_cb[size_t(cid) * rank + t]) : 0.0f;
    const float dot = DFlashBlockSum256(part, smem);
    if (t == 0) {
      scores[(size_t(e) * k + p) * k + c] = DFlashSoftcap(unary[e * k + c] + DFlashRoundBf16(dot), cap);
    }
  }
}

// Path walk, one thread (rows * k <= 16 * 32 work items). temperature <= 0 selects greedy (argmax, first max)
// and writes one-hot q rows; otherwise index = #(u >= cumsum(softmax(scores / T))) clamped to k - 1.
__global__ void __launch_bounds__(32) DFlashWalkKernel(const float* __restrict__ scores,
                                                       const int* __restrict__ cand_ids, int rows, int k,
                                                       const float* __restrict__ uniforms, float temperature,
                                                       int* __restrict__ path, int* __restrict__ tokens,
                                                       float* __restrict__ q, uint64_t seed = 0,
                                                       uint64_t position = 0) {
  // One lane per candidate. A token keeps its noise when the rank or predecessor changes.
  if (!uniforms && temperature > 0.0f) {
    const int lane = threadIdx.x;
    int prev = 0;
    for (int e = 0; e < rows; ++e) {
      const int id = lane < k ? cand_ids[e * k + lane] : INT_MAX;
      const auto u = crucible::sampling::KeyedUniform(seed, position + e, id);
      const float logit = lane < k ? scores[(size_t(e) * k + prev) * k + lane] : -INFINITY;
      float mx = logit;
      for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d));
      const float weight = expf((logit - mx) / temperature);
      float sum = weight;
      for (int d = 16; d; d >>= 1) sum += __shfl_xor(sum, d);
      if (lane < k) q[e * k + lane] = weight / sum;
      double rate = double(weight) / -log(u);
      int winner = id, rank = lane;
      for (int d = 16; d; d >>= 1) {
        const double other = __shfl_xor(rate, d);
        const int token = __shfl_xor(winner, d), index = __shfl_xor(rank, d);
        if (other > rate || (other == rate && token < winner)) {
          rate = other;
          winner = token;
          rank = index;
        }
      }
      prev = rank;
      if (!lane) {
        path[e] = rank;
        tokens[e] = winner;
      }
    }
    return;
  }
  if (threadIdx.x != 0) return;
  int prev = 0;
  for (int e = 0; e < rows; ++e) {
    const float* s = scores + (size_t(e) * k + prev) * k;
    float* qe = q + size_t(e) * k;
    int idx = 0;
    if (!(temperature > 0.0f)) {
      for (int c = 1; c < k; ++c) {
        if (s[c] > s[idx]) idx = c;
      }
      for (int c = 0; c < k; ++c) qe[c] = c == idx ? 1.0f : 0.0f;
    } else {
      float mx = -INFINITY;
      for (int c = 0; c < k; ++c) mx = fmaxf(mx, s[c]);
      float l = 0.0f;
      for (int c = 0; c < k; ++c) {
        qe[c] = expf((s[c] - mx) / temperature);
        l += qe[c];
      }
      float cum = 0.0f;
      for (int c = 0; c < k; ++c) {
        qe[c] /= l;
        cum += qe[c];
        if (uniforms[e] >= cum) ++idx;
      }
      idx = min(idx, k - 1);
    }
    path[e] = idx;
    tokens[e] = cand_ids[e * k + idx];
    prev = idx;
  }
}

// ---- Host launch helpers -----------------------------------------------------------------------------

// Multi-row BF16 WMMA projection for DFlash2 (RM = 1: 16 rows, RM = 2: 32 rows, RM = 4: 64 rows).
// Reads each 16x16 BF16 weight tile ONCE across all RM*16 rows, reusing the same 8 KiB LDS partial
// buffer across RM output waves (0 spills, 4x fewer DRAM weight reads on B=8 batched DFlash2).
template <int RM>
__global__ void __launch_bounds__(256) DFlashWmmaKernel(
    const float* __restrict__ x, int rows, const uint16_t* __restrict__ w,
    int out_dim, int in_dim, float* __restrict__ out) {
  using B16 = short __attribute__((ext_vector_type(16)));
  using F8 = float __attribute__((ext_vector_type(8)));
  using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, i = lane & 15;
  const int row0 = blockIdx.y * (RM * 16), col = blockIdx.x * 16 + i;
  const uint16_t* w_base = w + size_t(blockIdx.x * 16) * size_t(in_dim);
  const __amdgpu_buffer_rsrc_t w_rsrc =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(w_base), short(0), 16 * in_dim * 2, 0x31004000);
  const uint32_t w_row_off = uint32_t(i) * uint32_t(in_dim) * 2u;
  F8 acc[RM] = {};
  const int k0 = 16 * wave;
  if (k0 < in_dim) {
    U32x4 packed = __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, w_row_off + uint32_t(k0 + half * 8) * 2u, 0, 0);
    for (int k = k0; k < in_dim; k += 128) {
      const U32x4 cur_w = packed;
      const int k_next = k + 128;
      if (k_next < in_dim) {
        packed = __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, w_row_off + uint32_t(k_next + half * 8) * 2u, 0, 0);
      }
      B16 b = {};
      const uint32_t words[] = {cur_w[0], cur_w[1], cur_w[2], cur_w[3]};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned peer = __shfl_xor(words[j], 16);
        const unsigned lo = half ? peer : words[j], hi = half ? words[j] : peer;
        b[2 * j] = short(lo); b[2 * j + 1] = short(lo >> 16);
        b[2 * j + 8] = short(hi); b[2 * j + 9] = short(hi >> 16);
      }
#pragma unroll
      for (int rm = 0; rm < RM; ++rm) {
        const int r = row0 + rm * 16 + i;
        if (rm == 0 || row0 + rm * 16 < rows) {
          B16 a = {};
          if (r < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r) * in_dim + k);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float4 xv = x4[q];
              a[4 * q + 0] = short(__float_as_uint(xv.x) >> 16);
              a[4 * q + 1] = short(__float_as_uint(xv.y) >> 16);
              a[4 * q + 2] = short(__float_as_uint(xv.z) >> 16);
              a[4 * q + 3] = short(__float_as_uint(xv.w) >> 16);
            }
          }
          acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[rm]);
        }
      }
    }
  }
  __shared__ float partial[8][8][32];
#pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    if (row0 + rm * 16 >= rows) break;
    if (rm > 0) __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) partial[wave][j][lane] = acc[rm][j];
    __syncthreads();
    const int r = row0 + rm * 16 + 2 * wave + half;
    if (r < rows) {
      float sum = 0.0f;
#pragma unroll
      for (int p = 0; p < 8; ++p) sum += partial[p][wave][lane];
      out[size_t(r) * out_dim + col] = DFlashRoundBf16(sum);
    }
  }
}

inline void LaunchDFlashWmma(const float* x, int rows, const uint16_t* w, int out_dim, int in_dim, float* out,
                             hipStream_t stream) {
  if (rows > 32) {
    DFlashWmmaKernel<4><<<dim3(out_dim / 16, (rows + 63) / 64), 256, 0, stream>>>(x, rows, w, out_dim, in_dim, out);
  } else if (rows > 16) {
    DFlashWmmaKernel<2><<<dim3(out_dim / 16, (rows + 31) / 32), 256, 0, stream>>>(x, rows, w, out_dim, in_dim, out);
  } else {
    DFlashWmmaKernel<1><<<dim3(out_dim / 16, (rows + 15) / 16), 256, 0, stream>>>(x, rows, w, out_dim, in_dim, out);
  }
  HIP_OK(hipGetLastError());
}

inline void LaunchDFlashLinear(const float* x, int rows, const uint16_t* w, int out_dim, int in_dim, float* out,
                               hipStream_t stream, bool bf16_input = true, bool exact_linear = false) {
  if (!exact_linear && bf16_input && rows >= 4 && in_dim % 16 == 0 && out_dim % 16 == 0) {
    return LaunchDFlashWmma(x, rows, w, out_dim, in_dim, out, stream);
  }
  if (rows > 32) {
    DFlashBf16LinearSharedKernel<16, 2><<<dim3((out_dim + 15) / 16, (rows + 15) / 16), 256, 0, stream>>>(
        x, rows, w, out_dim, in_dim, out);
  } else if (rows > 1) {
    DFlashBf16LinearSharedKernel<8, 1><<<dim3((out_dim + 7) / 8, (rows + 7) / 8), 256, 0, stream>>>(
        x, rows, w, out_dim, in_dim, out);
  } else if (rows == 1) {
    DFlashBf16LinearKernel<<<(out_dim + 7) / 8, 256, 0, stream>>>(x, 1, w, out_dim, in_dim, out, out_dim);
  }
  HIP_OK(hipGetLastError());
}

// ---------------------------------------------------------------------------
// Multi-stream batched DFlash 2 kernels (B = 1..8 independent draft streams)
// ---------------------------------------------------------------------------
struct DFlashBatchMeta8 {
  int pos[kDFlashMaxSlotBatch];
  int ctx_rows[kDFlashMaxSlotBatch];
  int anchor[kDFlashMaxSlotBatch];
  float temperature[kDFlashMaxSlotBatch];
  uint64_t seed[kDFlashMaxSlotBatch];
};

struct DFlashBatchRings8 {
  const uint16_t* k[kDFlashMaxSlotBatch];
  const uint16_t* v[kDFlashMaxSlotBatch];
};

struct DFlashBatchWriteRings8 {
  uint16_t* k[kDFlashMaxSlotBatch];
  uint16_t* v[kDFlashMaxSlotBatch];
};

__global__ void __launch_bounds__(256) DFlashConvBatchKernel(
    const float* __restrict__ x, const float* __restrict__ proj, const uint16_t* __restrict__ base,
    int side, int d, int taps, int group_size, int blk_size, float* __restrict__ y) {
  const int row = int(blockIdx.y);
  const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (c >= d) return;
  const int b = row / blk_size;
  const int t = row - b * blk_size;
  const int row0 = b * blk_size;
  const int groups = d / group_size, nc = 2 * taps * groups, grp = c / group_size;
  float acc = 0.0f;
  for (int tap = 0; tap < taps && tap <= t; ++tap) {
    const float delta = DFlashRoundBf16(proj[size_t(row) * nc + side * taps * groups + tap * groups + grp]);
    acc += (DFlashBf16ToF32(base[size_t(side * taps + tap) * d + c]) + delta) * x[size_t(row0 + t - tap) * d + c];
  }
  y[size_t(row) * d + c] = DFlashRoundBf16(acc);
}

__global__ void __launch_bounds__(256) DFlashConvFinishAddNormBatchKernel(
    const float* __restrict__ x, const float* __restrict__ proj, const uint16_t* __restrict__ base,
    float* __restrict__ residual, const uint16_t* __restrict__ norm_w, int d, int taps, int group_size, float eps,
    int blk_size, int row_begin, float* __restrict__ y_norm) {
  __shared__ float smem[8];
  const int out_row = int(blockIdx.x);
  const int per = blk_size - row_begin;
  const int b = out_row / per;
  const int t = (out_row - b * per) + row_begin;
  const int row0 = b * blk_size;
  const int row = row0 + t;
  const int groups = d / group_size, nc = 2 * taps * groups;
  float vals[kDFlashNormPer];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kDFlashNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    vals[k] = 0.0f;
    if (c < d) {
      const int grp = c / group_size;
      float acc = 0.0f;
      for (int tap = 0; tap < taps && tap <= t; ++tap) {
        const float delta = DFlashRoundBf16(proj[size_t(row) * nc + taps * groups + tap * groups + grp]);
        acc += (DFlashBf16ToF32(base[size_t(taps + tap) * d + c]) + delta) * x[size_t(row0 + t - tap) * d + c];
      }
      const float s = DFlashRoundBf16(DFlashRoundBf16(acc) + residual[size_t(row) * d + c]);
      residual[size_t(row) * d + c] = s;
      vals[k] = s;
      ss += s * s;
    }
  }
  const float inv = rsqrtf(DFlashBlockSum256(ss, smem) / float(d) + eps);
#pragma unroll
  for (int k = 0; k < kDFlashNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    if (c < d) y_norm[size_t(out_row) * d + c] = DFlashRoundBf16(vals[k] * inv * DFlashBf16ToF32(norm_w[c]));
  }
}

__global__ void __launch_bounds__(64) DFlashBlockQkNormRopeBatchKernel(
    float* __restrict__ q, float* __restrict__ k, const uint16_t* __restrict__ qn, const uint16_t* __restrict__ kn,
    int q_heads, int kv_heads, int head_dim, float eps, float theta, int blk_size, DFlashBatchMeta8 meta) {
  __shared__ float smem[2];
  const int bh = int(blockIdx.x), row = int(blockIdx.y), i = int(threadIdx.x), half = head_dim / 2;
  const int b = row / blk_size, t = row - b * blk_size;
  const bool is_k = bh >= q_heads;
  const int h = is_k ? bh - q_heads : bh;
  float* p = is_k ? k + (size_t(row) * kv_heads + h) * head_dim : q + (size_t(row) * q_heads + h) * head_dim;
  const bool live = i < half;
  float a = live ? p[i] : 0.0f, bval = live ? p[i + half] : 0.0f;
  DFlashHeadNormRopeDev(a, bval, live, is_k ? kn : qn, i, half, head_dim, eps, theta, meta.pos[b] + t, smem);
  if (live) {
    p[i] = DFlashRoundBf16(a);
    p[i + half] = DFlashRoundBf16(bval);
  }
}

__global__ void __launch_bounds__(32) DFlashBlockAttnBatchKernel(
    const float* __restrict__ q, DFlashBatchRings8 rings,
    const float* __restrict__ kb, const float* __restrict__ vb,
    int q_heads, int kv_heads, int head_dim, int blk_size, int window, DFlashBatchMeta8 meta,
    float* __restrict__ out) {
  const int qh = int(blockIdx.x), row = int(blockIdx.y), lane = int(threadIdx.x);
  const int b = row / blk_size, r = row - b * blk_size;
  const int row0 = b * blk_size;
  const int pos = meta.pos[b], ctx_rows = meta.ctx_rows[b];
  const uint16_t* k_ring = rings.k[b];
  const uint16_t* v_ring = rings.v[b];
  const int kvh = qh / (q_heads / kv_heads), kvd = kv_heads * head_dim;
  const int per = head_dim / 32;  // 1..4 (4 for Mini head_dim=128)
  const float scale = rsqrtf(float(head_dim));
  float qv[4], acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    qv[j] = j < per ? q[(size_t(row) * q_heads + qh) * head_dim + lane * per + j] : 0.0f;
    acc[j] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  auto step = [&](float dot_part, const float* vv) {
    const float s = WaveSum(dot_part) * scale;
    const float m_new = fmaxf(m, s);
    const float alpha = l > 0.0f ? __expf(m - m_new) : 0.0f;
    const float beta = __expf(s - m_new);
    l = fmaf(l, alpha, beta);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], alpha, beta * vv[j]);
    m = m_new;
  };
  const int first = max(pos - ctx_rows, pos + r - window + 1);
  if (per == 4) {
    for (int p = first; p < pos; ++p) {
      const size_t off = size_t(p % window) * kvd + size_t(kvh) * head_dim + size_t(lane) * 4;
      const uint2 kp = *reinterpret_cast<const uint2*>(k_ring + off);
      const uint2 vp = *reinterpret_cast<const uint2*>(v_ring + off);
      const float k0 = __uint_as_float(kp.x << 16), k1 = __uint_as_float(kp.x & 0xFFFF0000u);
      const float k2 = __uint_as_float(kp.y << 16), k3 = __uint_as_float(kp.y & 0xFFFF0000u);
      const float vv[4] = {__uint_as_float(vp.x << 16), __uint_as_float(vp.x & 0xFFFF0000u),
                           __uint_as_float(vp.y << 16), __uint_as_float(vp.y & 0xFFFF0000u)};
      step(qv[0] * k0 + qv[1] * k1 + qv[2] * k2 + qv[3] * k3, vv);
    }
    for (int jrow = 0; jrow < blk_size; ++jrow) {
      const size_t off = size_t(row0 + jrow) * kvd + size_t(kvh) * head_dim + size_t(lane) * 4;
      const float4 kf = *reinterpret_cast<const float4*>(kb + off);
      const float4 vf = *reinterpret_cast<const float4*>(vb + off);
      const float vv[4] = {vf.x, vf.y, vf.z, vf.w};
      step(qv[0] * kf.x + qv[1] * kf.y + qv[2] * kf.z + qv[3] * kf.w, vv);
    }
  } else {
    for (int p = first; p < pos; ++p) {
      const size_t off = size_t(p % window) * kvd + size_t(kvh) * head_dim + size_t(lane) * per;
      float d = 0.0f, vv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const bool on = j < per;
        d += on ? qv[j] * DFlashBf16ToF32(k_ring[off + j]) : 0.0f;
        vv[j] = on ? DFlashBf16ToF32(v_ring[off + j]) : 0.0f;
      }
      step(d, vv);
    }
    for (int jrow = 0; jrow < blk_size; ++jrow) {
      const size_t off = size_t(row0 + jrow) * kvd + size_t(kvh) * head_dim + size_t(lane) * per;
      float d = 0.0f, vv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const bool on = j < per;
        d += on ? qv[j] * kb[off + j] : 0.0f;
        vv[j] = on ? vb[off + j] : 0.0f;
      }
      step(d, vv);
    }
  }
  const float inv_l = 1.0f / l;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < per) out[(size_t(row) * q_heads + qh) * head_dim + lane * per + j] = DFlashRoundBf16(acc[j] * inv_l);
  }
}

__global__ void __launch_bounds__(256) DFlashBlockAttnBatchCoopKernel(
    const float* __restrict__ q, DFlashBatchRings8 rings, const float* __restrict__ kb, const float* __restrict__ vb,
    int q_heads, int kv_heads, int head_dim, int blk_size, int window, DFlashBatchMeta8 meta,
    float* __restrict__ out) {
  const int b = int(blockIdx.z);
  DFlashBlockAttnCoopBody<2>(
      q, rings.k[b], rings.v[b], kb, vb, q_heads, kv_heads, head_dim, blk_size, b * blk_size, int(blockIdx.y) * 8,
      window, meta.pos[b], meta.ctx_rows[b], int(blockIdx.x) * 2, out);
}

inline void LaunchDFlashBlockAttnBatch(
    const float* q, DFlashBatchRings8 rings, const float* kb, const float* vb,
    int q_heads, int kv_heads, int head_dim, int blk_size, int batch_size, int window, DFlashBatchMeta8 meta,
    float* out, hipStream_t stream) {
  if (head_dim <= 128 && (head_dim % 32) == 0 && (q_heads / kv_heads) % 2 == 0) {
    DFlashBlockAttnBatchCoopKernel<<<dim3(q_heads / 2, (blk_size + 7) / 8, batch_size), 256, 0, stream>>>(
        q, rings, kb, vb, q_heads, kv_heads, head_dim, blk_size, window, meta, out);
    return;
  }
  DFlashBlockAttnBatchKernel<<<dim3(q_heads, batch_size * blk_size), 32, 0, stream>>>(
      q, rings, kb, vb, q_heads, kv_heads, head_dim, blk_size, window, meta, out);
}

__global__ void __launch_bounds__(256) DFlashLatticeBatchKernel(
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
    const float* __restrict__ hproj, const int* __restrict__ cand_ids,
    const float* __restrict__ unary, DFlashBatchMeta8 meta, int proposals, int k,
    int rank, float cap, float* __restrict__ scores) {
  __shared__ float smem[8];
  const int p = int(blockIdx.x), row = int(blockIdx.y), t = int(threadIdx.x);
  const int b = row / proposals, e = row - b * proposals;
  const int pred_raw = (e == 0) ? meta.anchor[b] : cand_ids[(row - 1) * k + p];
  const int pred = pred_raw >= 0 ? pred_raw : 0;
  const float ph = t < rank ? DFlashRoundBf16(DFlashBf16ToF32(pred_cb[size_t(pred) * rank + t]) *
                                              hproj[size_t(row) * rank + t])
                            : 0.0f;
  for (int c = 0; c < k; ++c) {
    const int cid_raw = cand_ids[row * k + c];
    const int cid = cid_raw >= 0 ? cid_raw : 0;
    const float part = t < rank ? ph * DFlashBf16ToF32(succ_cb[size_t(cid) * rank + t]) : 0.0f;
    const float dot = DFlashBlockSum256(part, smem);
    if (t == 0) {
      scores[(size_t(row) * k + p) * k + c] = DFlashSoftcap(unary[row * k + c] + DFlashRoundBf16(dot), cap);
    }
  }
}

template <bool Confidence>
__global__ void __launch_bounds__(32) DFlashWalkBatchKernel(
    const float* __restrict__ scores, const int* __restrict__ cand_ids, int proposals, int k,
    DFlashBatchMeta8 meta, int* __restrict__ path, int* __restrict__ tokens, float* __restrict__ q,
    float* __restrict__ confidence) {
  const int b = int(blockIdx.x);
  const int lane = int(threadIdx.x);
  const float temperature = meta.temperature[b];
  const uint64_t seed = meta.seed[b];
  const uint64_t position = uint64_t(meta.pos[b]) + 1u;
  const float* sc_b = scores + size_t(b) * size_t(proposals) * size_t(k) * size_t(k);
  const int* cand_b = cand_ids + size_t(b) * size_t(proposals) * size_t(k);
  int* path_b = path + size_t(b) * size_t(proposals);
  int* tok_b = tokens + size_t(b) * size_t(proposals);
  float* q_b = q + size_t(b) * size_t(proposals) * size_t(k);
  int prev = 0;
  if (temperature > 0.0f) {
    for (int e = 0; e < proposals; ++e) {
      const int id = lane < k ? cand_b[e * k + lane] : INT_MAX;
      const auto u = crucible::sampling::KeyedUniform(seed, position + uint64_t(e), id);
      const float logit = lane < k ? sc_b[(size_t(e) * k + prev) * k + lane] : -INFINITY;
      float mx = logit;
      for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d));
      const float weight = expf((logit - mx) / temperature);
      float sum = weight;
      for (int d = 16; d; d >>= 1) sum += __shfl_xor(sum, d);
      if (lane < k) q_b[e * k + lane] = weight / sum;
      double rate = double(weight) / -log(u);
      int winner = id, rank = lane;
      for (int d = 16; d; d >>= 1) {
        const double other = __shfl_xor(rate, d);
        const int token = __shfl_xor(winner, d), index = __shfl_xor(rank, d);
        if (other > rate || (other == rate && token < winner)) {
          rate = other;
          winner = token;
          rank = index;
        }
      }
      prev = rank;
      if constexpr (Confidence) {
        if (lane == rank) confidence[b * proposals + e] = weight / sum;
      }
      if (!lane) {
        path_b[e] = rank;
        tok_b[e] = winner;
      }
    }
  } else if (lane == 0) {
    for (int e = 0; e < proposals; ++e) {
      const float* s = sc_b + (size_t(e) * k + prev) * k;
      int idx = 0;
      for (int c = 1; c < k; ++c) {
        if (s[c] > s[idx]) idx = c;
      }
      path_b[e] = idx;
      tok_b[e] = cand_b[e * k + idx];
      if constexpr (Confidence) {
        // Greedy never writes q. Normalize the chosen predecessor's logits at T=1.
        float sum = 0;
        for (int c = 0; c < k; ++c) sum += expf(s[c] - s[idx]);
        confidence[b * proposals + e] = 1.f / sum;
      }
      prev = idx;
    }
  }
}

__global__ void __launch_bounds__(256) DFlashGatherTapsBatchKernel(
    const float* __restrict__ src_taps, const int* __restrict__ src_rows, int feat_width, float* __restrict__ dst_taps) {
  const int m = int(blockIdx.x);
  const float* src = src_taps + size_t(src_rows[m]) * size_t(feat_width);
  float* dst = dst_taps + size_t(m) * size_t(feat_width);
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0;
  if (aligned16 && (feat_width & 3) == 0) {
    const int n4 = feat_width >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int i = int(threadIdx.x); i < n4; i += 256) d4[i] = s4[i];
  } else {
    for (int i = int(threadIdx.x); i < feat_width; i += 256) dst[i] = src[i];
  }
}

__global__ void __launch_bounds__(64) DFlashCtxKvWriteBatchKernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in, const uint16_t* __restrict__ kn,
    int kv_heads, int head_dim, float eps, float theta, int window,
    const int* __restrict__ dst_slot, const int* __restrict__ dst_pos,
    DFlashBatchWriteRings8 rings) {
  __shared__ float smem[2];
  const int h = int(blockIdx.x), r = int(blockIdx.y), i = int(threadIdx.x), half = head_dim / 2, kvd = kv_heads * head_dim;
  const bool live = i < half;
  const float* kr = k_in + size_t(r) * kvd + size_t(h) * head_dim;
  const float* vr = v_in + size_t(r) * kvd + size_t(h) * head_dim;
  float a = live ? kr[i] : 0.0f, bval = live ? kr[i + half] : 0.0f;
  const int pos = dst_pos[r];
  DFlashHeadNormRopeDev(a, bval, live, kn, i, half, head_dim, eps, theta, pos, smem);
  if (!live) return;
  const int slot = dst_slot[r];
  const size_t off = size_t(pos % window) * kvd + size_t(h) * head_dim;
  rings.k[slot][off + i] = DFlashF32ToBf16(a);
  rings.k[slot][off + i + half] = DFlashF32ToBf16(bval);
  rings.v[slot][off + i] = DFlashF32ToBf16(vr[i]);
  rings.v[slot][off + i + half] = DFlashF32ToBf16(vr[i + half]);
}

}  // namespace crucible::inkling2
