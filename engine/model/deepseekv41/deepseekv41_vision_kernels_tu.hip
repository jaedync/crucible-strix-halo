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

__device__ __forceinline__ float Dsv41VisWarpReduceSum(float v) {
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
    float acc = 0.0f;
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
      acc += wrow[k] * norm;
    }
    acc = Dsv41VisWarpReduceSum(acc);
    if (lane == 0) {
      if (bias_h != nullptr) acc += bias_h[o];
      float v = acc;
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

  __shared__ float s_red[8];
  float sum_sq = 0.0f;
  for (int i = tid; i < dim; i += 256) {
    const float v = src[i];
    sum_sq += v * v;
  }
  sum_sq = Dsv41VisWarpReduceSum(sum_sq);
  if (lane == 0) s_red[warp] = sum_sq;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
    for (int i = 0; i < 8; ++i) total += s_red[i];
    s_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float rstd = s_red[0];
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
  const float log_theta = logf(rope_theta);
  for (int pair = tid; pair < half; pair += 64) {
    const bool is_w = (pair >= quarter);
    const int k = is_w ? (pair - quarter) : pair;
    const int pos = is_w ? gw : gh;
    const float inv_freq = expf(-log_theta * (static_cast<float>(2 * k) / static_cast<float>(half)));
    const float angle = static_cast<float>(pos) * inv_freq;
    float s, c;
    sincosf(angle, &s, &c);

    const int i0 = pair;
    const int i1 = pair + half;
    const float q0 = s_q[i0];
    const float q1 = s_q[i1];
    float oq0 = q0 * c - q1 * s;
    float oq1 = q1 * c + q0 * s;
    const float k0 = s_k[i0];
    const float k1 = s_k[i1];
    float ok0 = k0 * c - k1 * s;
    float ok1 = k1 * c + k0 * s;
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

// Normalize each channel once, rather than once per output of the patch projection.
__global__ void __launch_bounds__(256) Dsv41VisionPatchInputKernel(
    const uint8_t* __restrict__ rgb, int grid_w, int patch, bool round_bf16, float* __restrict__ out) {
  const int row = blockIdx.x, plane = patch * patch;
  const int y0 = (row / grid_w) * patch, x0 = (row % grid_w) * patch;
  for (int i = threadIdx.x; i < 3 * plane; i += 256) {
    const int y = y0 + (i % plane) / patch, x = x0 + i % patch;
    const size_t pixel = static_cast<size_t>(y) * grid_w * patch + x;
    const float norm = (rgb[3 * pixel + i / plane] / 255.f - .5f) / .5f;
    out[static_cast<size_t>(row) * 3 * plane + i] = round_bf16 ? Dsv41VisRoundBf16(norm) : norm;
  }
}

// A 64 by 64 tile reuses each input and filter across 64 outputs. Keep activations and sums in FP32.
template <typename Weight>
__global__ void __launch_bounds__(256) Dsv41VisionProjectKernel(
    const float* __restrict__ x, const Weight* __restrict__ weight, const float* __restrict__ bias,
    int rows, int width, int hidden, bool round_bf16, float* __restrict__ out) {
  // Skew successive rows to distribute transposed stores over the LDS banks.
  __shared__ float a[16][68], b[16][68];
  const int tid = threadIdx.x, r = tid >> 4, c = tid & 15;
  const int row = blockIdx.y * 64, col = blockIdx.x * 64;
  float sum[4][4] = {};
  for (int k = 0; k < width; k += 16) {
#pragma unroll
    for (int i = r; i < 64; i += 16) {
      a[c][i] = row + i < rows && k + c < width ? x[static_cast<size_t>(row + i) * width + k + c] : 0.f;
      b[c][i] = col + i < hidden && k + c < width
                    ? static_cast<float>(weight[static_cast<size_t>(col + i) * width + k + c]) : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 16; ++t) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[i][j] = fmaf(a[t][r + i * 16], b[t][c + j * 16], sum[i][j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int dest = row + r + i * 16;
    if (dest >= rows) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int ch = col + c + j * 16;
      if (ch >= hidden) continue;
      const float y = sum[i][j] + (bias ? bias[ch] : 0.f);
      out[static_cast<size_t>(dest) * hidden + ch] = round_bf16 ? Dsv41VisRoundBf16(y) : y;
    }
  }
}

// For the 64-channel tower, each wave computes K Q^T and V^T P as in HY4.
// Lanes j and j+16 share one query. The two halves own even and odd keys respectively.
using VisTile = short __attribute__((ext_vector_type(16)));
using VisHalf = _Float16 __attribute__((ext_vector_type(16)));
using VisAcc = float __attribute__((ext_vector_type(8)));
constexpr int kVisHead = 64;
constexpr int kVisQueries = 128;
constexpr int kVisKeys = 32;
constexpr int kVisFragments = kVisHead / 16;
constexpr float kVisScale = 1.4426950408889634f / 8.f;  // log2(e) / sqrt(64)

// One 16-value LDS row. Lanes of a wave read 16 consecutive rows. With the pad, the eight rows of one LDS clock use
// different banks.
struct alignas(16) VisRow {
  short v[24];
};
__device__ __forceinline__ VisTile LoadVisRow(const VisRow& row) {
  VisTile t;
  __builtin_memcpy(&t, row.v, sizeof(t));
  return t;
}
__device__ __forceinline__ void StoreVisRow(VisRow& row, VisTile t) { __builtin_memcpy(row.v, &t, sizeof(t)); }

template <bool Bf16>
__device__ __forceinline__ short VisElement(float v) {
  if constexpr (Bf16) return static_cast<short>(__float_as_uint(Dsv41VisRoundBf16(v)) >> 16);
  return __builtin_bit_cast(short, _Float16(v));
}

template <bool Bf16>
__device__ __forceinline__ VisAcc VisMma(VisTile a, VisTile b, VisAcc acc) {
  if constexpr (Bf16) return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(VisHalf, a), __builtin_bit_cast(VisHalf, b), acc);
}

// The norm buffer is dead after QKV. Use it for two 16-bit planes, with V transposed in panels of 16.
// Clear both tails: a zero probability cannot suppress a NaN from an earlier image.
template <bool Bf16>
__global__ void __launch_bounds__(128) Dsv41VisionPackKvKernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, int rows, int padded,
    short* __restrict__ packed, int* wide) {
  __shared__ short trans[16][kVisHead + 2];
  // Neighbouring groups read all the heads of the same rows instead of striding through the entire image.
  const int h = blockIdx.x, row0 = blockIdx.y * 16;
  if constexpr (Bf16) {
    if (wide && !wide[h]) return;
  }
  float peak = 0.f;
  const size_t base = (static_cast<size_t>(h) * padded + row0) * kVisHead;
  const size_t plane = static_cast<size_t>(gridDim.x) * padded * kVisHead;
#pragma unroll
  for (int i = threadIdx.x; i < 16 * kVisHead; i += 128) {
    const int r = i / kVisHead, d = i % kVisHead;
    const size_t idx = (static_cast<size_t>(row0 + r) * gridDim.x + h) * kVisHead + d;
    const float key = row0 + r < rows ? k[idx] : 0.f;
    const float val = row0 + r < rows ? v[idx] : 0.f;
    packed[base + i] = VisElement<Bf16>(key);
    trans[r][d] = VisElement<Bf16>(val);
    if constexpr (!Bf16) {
      const float query = row0 + r < rows ? q[idx] : 0.f;
      peak = fmaxf(peak, fmaxf(fabsf(query), fmaxf(fabsf(key), fabsf(val))));
    }
  }
  if constexpr (!Bf16) {
    if (peak > 65504.f) atomicExch(wide + h, 1);
  }
  __syncthreads();
#pragma unroll
  for (int i = threadIdx.x; i < 16 * kVisHead; i += 128) {
    packed[plane + base + i] = trans[i % 16][i / 16];
  }
}

// In exact mode Q, K and V already carry the model's BF16 values. Decompose each FP32 probability
// into three BF16 terms so the value product retains FP32 precision instead of rounding P to BF16.
template <bool Exact>
__device__ __forceinline__ void VisAccumulatePanel(VisAcc score, float peak, const VisRow* v, int col, int odd,
                                                   VisAcc* value, float& mass) {
  VisTile p[Exact ? 3 : 1];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float x = exp2f((score[i] - peak) * kVisScale);
    mass += x;
    const float other = __shfl_xor(x, 16);
    float a = odd ? other : x, b = odd ? x : other;
#pragma unroll
    for (int j = 0; j < (Exact ? 3 : 1); ++j) {
      p[j][2 * i] = VisElement<Exact>(a);
      p[j][2 * i + 1] = VisElement<Exact>(b);
      if constexpr (Exact) {
        a -= __uint_as_float(static_cast<uint32_t>(p[j][2 * i]) << 16);
        b -= __uint_as_float(static_cast<uint32_t>(p[j][2 * i + 1]) << 16);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kVisFragments; ++t) {
    const VisTile vt = LoadVisRow(v[t * 16 + col]);
#pragma unroll
    for (int j = 0; j < (Exact ? 3 : 1); ++j) value[t] = VisMma<Exact>(vt, p[j], value[t]);
    __builtin_amdgcn_sched_barrier(0);
  }
}

template <bool Exact>
__global__ void __launch_bounds__(256) Dsv41VisionFlashKernel(
    const float* __restrict__ q, const VisTile* __restrict__ packed, int rows, int padded, bool round_bf16,
    float* __restrict__ out, const int* wide) {
  if (wide && static_cast<bool>(wide[blockIdx.y]) != Exact) return;
  constexpr int panel = 16 * kVisFragments;
  constexpr int tiles = kVisKeys * kVisFragments;
  // Each panel has two buffers, so one barrier per step is enough. The output reuses their space.
  __shared__ union {
    struct {
      VisRow k[2][tiles], v[2][tiles];
    } panels;
    float rows[8][16][kVisHead];
  } lds;
  const int tid = threadIdx.x, col = tid & 15, odd = (tid >> 4) & 1;
  const int r = blockIdx.x * kVisQueries + (tid >> 5) * 16 + col;
  const size_t idx = (static_cast<size_t>(r) * gridDim.y + blockIdx.y) * kVisHead;
  const VisTile* head = packed + static_cast<size_t>(blockIdx.y) * padded * kVisFragments;
  const size_t plane = static_cast<size_t>(gridDim.y) * padded * kVisFragments;
  VisTile query[kVisFragments];
#pragma unroll
  for (int d = 0; d < kVisHead; ++d) query[d / 16][d % 16] = r < rows ? VisElement<Exact>(q[idx + d]) : 0;

  VisAcc value[kVisFragments] = {};
  float peak = -INFINITY, denom = 0.f;
  // Issue the next panel read before the matrix products. Stagger the K fragments in LDS so that
  // lanes loading the same channel group from different keys do not all hit the same bank.
  const int slot = tid & (tiles - 1);
  const VisTile* panel_src = head + (tid < tiles ? 0 : plane) + slot;
  VisTile pending = *panel_src;
  for (int first = 0; first < rows; first += kVisKeys) {
    const int s = (first / kVisKeys) & 1;
    const VisRow *k = lds.panels.k[s], *v = lds.panels.v[s];
    if (tid < tiles) StoreVisRow(lds.panels.k[s][(slot >> 2) + (slot & 3) * kVisKeys], pending);
    else StoreVisRow(lds.panels.v[s][slot], pending);
    __syncthreads();
    if (first + kVisKeys < rows) pending = panel_src[(first + kVisKeys) * kVisFragments];
    __builtin_amdgcn_sched_barrier(0);
    VisAcc scores[2] = {};
    float next = peak;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
#pragma unroll
      for (int t = 0; t < kVisFragments; ++t) {
        scores[b] = VisMma<Exact>(LoadVisRow(k[t * kVisKeys + b * 16 + col]), query[t], scores[b]);
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        scores[b][i] = first + 16 * b + 2 * i + odd < rows ? scores[b][i] : -INFINITY;
        next = fmaxf(next, scores[b][i]);
      }
    }
    next = fmaxf(next, __shfl_xor(next, 16));
    // Scale the difference to retain small gaps between large, nearly equal dots.
    const float alpha = exp2f((peak - next) * kVisScale);
    peak = next;
    float mass = 0.f;
#pragma unroll
    for (int t = 0; t < kVisFragments; ++t) value[t] *= alpha;
#pragma unroll
    for (int b = 0; b < 2; ++b) VisAccumulatePanel<Exact>(scores[b], peak, v + b * panel, col, odd, value, mass);
    denom = denom * alpha + (mass + __shfl_xor(mass, 16));
  }
  // The two lanes of a query hold alternate channels. Join them in LDS, then write whole rows.
  __syncthreads();
  const float inv = 1.f / denom;
  const int wave = tid >> 5;
#pragma unroll
  for (int d = 0; d < kVisHead / 2; ++d) {
    const float y = value[d / 8][d % 8] * inv;
    lds.rows[wave][col][2 * d + odd] = round_bf16 ? Dsv41VisRoundBf16(y) : y;
  }
  __syncthreads();
#pragma unroll
  for (int i = tid & 31; i < 16 * (kVisHead / 4); i += 32) {
    const int row = i / (kVisHead / 4), dest = blockIdx.x * kVisQueries + wave * 16 + row;
    if (dest >= rows) break;
    auto* dst = reinterpret_cast<float4*>(out + (static_cast<size_t>(dest) * gridDim.y + blockIdx.y) * kVisHead);
    dst[i % (kVisHead / 4)] = reinterpret_cast<const float4*>(lds.rows[wave][row])[i % (kVisHead / 4)];
  }
}

// Full bidirectional multi-head self-attention for vision patches [N, num_heads, head_dim].
// General head widths and unrounded exact inputs use Wave32 online FP32 softmax (8 queries/block x 16 K/V rows in 16 KiB LDS; head_dim <= 128).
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

  const float scale = rsqrtf(static_cast<float>(head_dim));
  const int n_chunks = (head_dim + 31) >> 5;  // <= 4 for head_dim <= 128
  const size_t q_off =
      (static_cast<size_t>(t) * static_cast<size_t>(num_heads) + static_cast<size_t>(h)) *
      static_cast<size_t>(head_dim);

  __shared__ float s_k[kKvTile][kDsv41VisionMaxHeadDim];
  __shared__ float s_v[kKvTile][kDsv41VisionMaxHeadDim];

  float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_reg[4] = {};
  if (t < N) {
    for (int c = 0; c < n_chunks; ++c) {
      const int d = (c << 5) + lane;
      if (d < head_dim) q_reg[c] = q_nxhxd[q_off + static_cast<size_t>(d)];
    }
  }
  float m_prev = -INFINITY;
  float l_prev = 0.0f;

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
      // Reduce each panel locally. Adding one key at a time loses small contributions on long, flat rows.
      float score[kKvTile];
      float peak = m_prev;
#pragma unroll
      for (int ks = 0; ks < kKvTile; ++ks) {
        if (ks >= s_count) break;
        float dot = 0.f;
        for (int c = 0; c < n_chunks; ++c) {
          const int d = (c << 5) + lane;
          if (d < head_dim) dot += q_reg[c] * s_k[ks][d];
        }
        score[ks] = Dsv41VisWarpReduceSum(dot) * scale;
        peak = fmaxf(peak, score[ks]);
      }
      float mass = 0.f, partial[4] = {};
#pragma unroll
      for (int ks = 0; ks < kKvTile; ++ks) {
        if (ks >= s_count) break;
        const float p = expf(score[ks] - peak);
        mass += p;
        for (int c = 0; c < n_chunks; ++c) {
          const int d = (c << 5) + lane;
          if (d < head_dim) partial[c] += p * s_v[ks][d];
        }
      }
      const float alpha = expf(m_prev - peak);
      l_prev = l_prev * alpha + mass;
      m_prev = peak;
#pragma unroll
      for (int c = 0; c < 4; ++c) acc_reg[c] = acc_reg[c] * alpha + partial[c];
    }
    __syncthreads();
  }

  if (t < N) {
    const float inv_l = 1.0f / l_prev;
    for (int c = 0; c < n_chunks; ++c) {
      const int d = (c << 5) + lane;
      if (d < head_dim) {
        float v = acc_reg[c] * inv_l;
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
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(col);
    float v = data[idx] + b;
    if (round_bf16) v = Dsv41VisRoundBf16(v);
    float g = 0.5f * v * (1.f + erff(v * kInvSqrt2));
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

void RunDsv41VisionLinearTu(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_out, bool exact_mode,
                            Dsv41VisionGpuWorkspace& ws, float* dst, hipStream_t stream) {
  // Unclamped SwiGLU can produce 65536 or more. Exact projections must not pack these inputs as FP16.
  if (exact_mode && lin.IsDenseF16() && rows >= 32) {
    hipLaunchKernelGGL(Dsv41VisionProjectKernel<__half>, dim3((lin.out_dim + 63) / 64, (rows + 63) / 64),
                       dim3(256), 0, stream, src, lin.weight_f16, nullptr, rows, lin.in_dim, lin.out_dim, round_out, dst);
    CheckVisionLaunch("DenseProjection");
    return;
  }
  RunDsv41DeviceLinearTu(lin, src, rows, round_out, exact_mode, ws.exl3_xh, ws.exl3_part, dst,
                         stream, ws.exl3_part_cap);
}

const float* RunDsv41VisionAttentionTu(Dsv41VisionGpuWorkspace& ws, int rows, bool bf16_inputs, bool round_bf16,
                                       bool exact_mode, hipStream_t stream) {
  if (rows <= 0 || rows > ws.max_patches) throw std::invalid_argument("invalid vision attention row count");
  const int heads = ws.vg.num_attention_heads, dim = ws.vg.HeadDim();
  const int padded = ((rows + kVisKeys - 1) / kVisKeys) * kVisKeys;
  if (dim == kVisHead && padded <= ws.max_patches && bf16_inputs) {
    // Recycle the QKV staging area for one flag per head. If an input exceeds FP16 range, leave that
    // head's K untouched until the BF16 pass repacks it. The stream orders the passes without a host read.
    int* wide = exact_mode ? nullptr : reinterpret_cast<int*>(ws.qkv_chunk);
    if (wide) HIP_OK(hipMemsetAsync(wide, 0, heads * sizeof(int), stream));
    auto run = [&]<bool Exact>() {
      hipLaunchKernelGGL(Dsv41VisionPackKvKernel<Exact>, dim3(heads, padded / 16), dim3(128), 0, stream,
                         ws.q, ws.k, ws.v, rows, padded, reinterpret_cast<short*>(ws.buf_h), wide);
      CheckVisionLaunch("PackKv");
      hipLaunchKernelGGL(Dsv41VisionFlashKernel<Exact>, dim3((rows + kVisQueries - 1) / kVisQueries, heads),
                         dim3(256), 0, stream, ws.q, reinterpret_cast<const VisTile*>(ws.buf_h), rows, padded,
                         round_bf16, ws.k, wide);
      CheckVisionLaunch("Flash");
    };
    if (!exact_mode) run.template operator()<false>();
    run.template operator()<true>();
    return ws.k;
  }
  hipLaunchKernelGGL(Dsv41VisionBidirectionalAttnKernel, dim3((rows + 7) / 8, heads), dim3(256), 0, stream,
                     ws.q, ws.k, ws.v, rows, heads, dim, round_bf16, ws.buf_h);
  CheckVisionLaunch("BidirectionalAttn");
  return ws.buf_h;
}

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

  auto project = [&](const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_out, float* dst) {
    RunDsv41VisionLinearTu(lin, src, rows, round_out, exact_mode, ws, dst, stream);
  };

  // Phase 0: upload RGB uint8 and run PatchEmbed -> ws.x [N, H].
  const size_t rgb_bytes = static_cast<size_t>(height) * static_cast<size_t>(width) * 3u;
  HIP_OK(hipMemcpyWithStream(ws.rgb_u8, rgb_hwc, rgb_bytes, hipMemcpyHostToDevice, stream));
  if (vg.PatchDim() <= H && N >= 64) {
    hipLaunchKernelGGL(Dsv41VisionPatchInputKernel, dim3(N), dim3(256), 0, stream, ws.rgb_u8, n_vit_w,
                       p, round_bf16, ws.buf_h);
    CheckVisionLaunch("PatchInput");
    hipLaunchKernelGGL(Dsv41VisionProjectKernel<float>, dim3((H + 63) / 64, (N + 63) / 64), dim3(256), 0, stream,
                       ws.buf_h, w.patch_embed_w, w.patch_embed_b, N, vg.PatchDim(), H, round_bf16, ws.x);
  } else {
    hipLaunchKernelGGL(Dsv41VisionPatchEmbedKernel,
                       dim3(static_cast<unsigned>((H + 7) / 8), ClampGridDimY(static_cast<size_t>(N))), dim3(256), 0,
                       stream, ws.rgb_u8, w.patch_embed_w, w.patch_embed_b, n_vit_h, n_vit_w, p, H, r_bf16, ws.x);
  }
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
        project(blk.wqkv, in_ptr, rc, /*round_bf16=*/false, ws.qkv_chunk);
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
        project(blk.wq, in_ptr, rc, /*round_bf16=*/false, q_tmp);
        project(blk.wk, in_ptr, rc, /*round_bf16=*/false, k_tmp);
        project(blk.wv, in_ptr, rc, /*round_bf16=*/false, v_tmp);
        hipLaunchKernelGGL(Dsv41VisionQkv2DRopeKernel, dim3(static_cast<unsigned>(rc * NH)), dim3(64), 0, stream,
                           q_tmp, k_tmp, v_tmp, blk.bq, blk.bk, blk.bv, 0, r0, rc, n_vit_w, NH, HD, vg.rope_theta,
                           r_bf16, ws.q, ws.k, ws.v);
      }
      CheckVisionLaunch("Qkv2DRope");
    }

    const float* attention = RunDsv41VisionAttentionTu(ws, N, round_bf16, round_bf16, exact_mode, stream);

    // Output projection wo + bias + residual add into ws.x (chunked by T_c, output staged in ws.q).
    for (int r0 = 0; r0 < N; r0 += T_c) {
      const int rc = std::min(T_c, N - r0);
      const float* in_ptr = attention + static_cast<size_t>(r0) * static_cast<size_t>(H);
      float* out_tmp = ws.q;  // Safe to reuse ws.q now that attention is done!
      project(blk.wo, in_ptr, rc, /*round_bf16=*/false, out_tmp);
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
        project(blk.w13, in_ptr, rc, round_bf16, ws.mlp_gu_chunk);
        hipLaunchKernelGGL(Dsv41VisionSwigluKernel,
                           dim3(static_cast<unsigned>((I + 255) / 256), ClampGridDimY(static_cast<size_t>(rc))),
                           dim3(256), 0, stream, ws.mlp_gu_chunk, nullptr, 1, rc, I, r_bf16, ws.mlp_mid_chunk);
      } else {
        float* g_tmp = ws.mlp_gu_chunk;
        float* u_tmp = ws.mlp_gu_chunk + static_cast<size_t>(rc) * static_cast<size_t>(I);
        project(blk.w_gate, in_ptr, rc, round_bf16, g_tmp);
        project(blk.w_up, in_ptr, rc, round_bf16, u_tmp);
        hipLaunchKernelGGL(Dsv41VisionSwigluKernel,
                           dim3(static_cast<unsigned>((I + 255) / 256), ClampGridDimY(static_cast<size_t>(rc))),
                           dim3(256), 0, stream, g_tmp, u_tmp, 0, rc, I, r_bf16, ws.mlp_mid_chunk);
      }
      CheckVisionLaunch("MlpSwiglu");
      // The current normalized rows are dead after the gate and up projections.
      float* w2_tmp = ws.buf_h + static_cast<size_t>(r0) * static_cast<size_t>(H);
      project(blk.w2, ws.mlp_mid_chunk, rc, /*round_bf16=*/false, w2_tmp);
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
    project(w.aligner_w1, in_ptr, rc, /*round_bf16=*/false, mid_ptr);
    hipLaunchKernelGGL(Dsv41VisionBiasGeluInplaceKernel,
                       dim3(static_cast<unsigned>((D_txt + 255) / 256), ClampGridDimY(static_cast<size_t>(rc))),
                       dim3(256), 0, stream, mid_ptr, w.aligner_b1, rc, D_txt, r_bf16);
    CheckVisionLaunch("AlignerW1Gelu");
  }

  // The assembled span still needs the second projection output, so reuse the completed unfold buffer.
  if (A_in < D_txt) {
    throw std::invalid_argument("deepseek_v41 vision gpu: aligner_in_dim < text_hidden_size unsupported");
  }
  float* aligned_out = ws.unfold;  // Safe to reuse ws.unfold now that aligner_w1 is complete!
  for (int r0 = 0; r0 < n_llm; r0 += T_c) {
    const int rc = std::min(T_c, n_llm - r0);
    const float* in_ptr = ws.al_mid + static_cast<size_t>(r0) * static_cast<size_t>(D_txt);
    float* out_ptr = aligned_out + static_cast<size_t>(r0) * static_cast<size_t>(D_txt);
    project(w.aligner_w2, in_ptr, rc, /*round_bf16=*/false, out_ptr);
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
