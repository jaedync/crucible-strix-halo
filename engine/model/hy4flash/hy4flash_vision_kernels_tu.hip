// SPDX-License-Identifier: Apache-2.0
// Hy4.1 ViT. Keep the learned patch grid, ViT blocks and perceive adapter in
// this TU. The six EXL3 projections per block use the target's host dispatch.
#include "../../gfx1151/common.h"
#include "hy4flash_tu_api.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace crucible::hy4flash {
namespace {
using H16 = _Float16 __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
constexpr int kPatchInputs = 3 * kVitPatch * kVitPatch;
constexpr int kMergeWidth = 4 * kVitDim;
constexpr int kFragments = (kVitHeadDim + 15) / 16, kHeadPad = kFragments * 16;
constexpr float kEps = 1.e-5f;
static_assert(kVitHeadDim == 72 && kVitPatch == 16 && kVitDim == 9 * 128);
static_assert(kVisionTileRows % 64 == 0 && kVisionTileRows <= 256);

__device__ __forceinline__ H16 Load16(const uint16_t* p) {
  H16 f;
  __builtin_memcpy(&f, __builtin_assume_aligned(p, 16), sizeof(f));
  return f;
}

__device__ __forceinline__ float Gelu(float x) {
  return .5f * x * (1.f + erff(x * .7071067811865475244f));
}

// The table starts after the class slot. Its logical NCHW view has a
// spatial stride of kVitDim, so interpolation needs no transposed copy.
__device__ __forceinline__ float Position(const uint16_t* grid, float y, float x, int d) {
  const int y0 = int(y), x0 = int(x);
  const int y1 = min(y0 + 1, kVitGrid - 1), x1 = min(x0 + 1, kVitGrid - 1);
  auto tap = [&](int i, int j) { return Bf16(grid[(i * kVitGrid + j) * kVitDim + d]); };
  const float fy = y - y0, fx = x - x0;
  return (1.f - fy) * ((1.f - fx) * tap(y0, x0) + fx * tap(y0, x1)) +
         fy * ((1.f - fx) * tap(y1, x0) + fx * tap(y1, x1));
}

// One 16x16 WMMA per wave. Each step reads a contiguous scanline of one
// patch directly from planar RGB. The convolution and learned grid share a store.
__global__ void __launch_bounds__(128) Hy4VisPatchEmbedKernel(
    const uint16_t* __restrict__ pixels, const uint16_t* __restrict__ weight, const uint16_t* bias,
    const uint16_t* __restrict__ grid, int n, int width, float inv_h, float inv_w, float* __restrict__ x) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int first = blockIdx.x * 16, r = min(first + (lane & 15), n - 1);
  const int out = (blockIdx.y * 4 + wave) * 16 + (lane & 15);
  const int pitch = kVitPatch * width;
  const int row = r / width, col = r % width;
  const int origin = (row * pitch + col) * kVitPatch;
  F8 sum = {};
#pragma unroll 4
  for (int i = 0; i < 3 * kVitPatch; ++i) {
    const int at = origin + (i / kVitPatch) * (n * kVitPatch * kVitPatch) + (i % kVitPatch) * pitch;
    const auto a = Load16(pixels + at), b = Load16(weight + out * kPatchInputs + i * kVitPatch);
    sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, sum);
  }
  // align_corners=False: map pixel centers, then clamp the outer taps.
  const float y = fminf(kVitGrid - 1.f, fmaxf(0.f, (row + .5f) * inv_h - .5f));
  const float z = fminf(kVitGrid - 1.f, fmaxf(0.f, (col + .5f) * inv_w - .5f));
  const float b = Fp16ToFloat(bias[out]);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int j = 2 * i + (lane >> 4);
    const float py = __shfl(y, j), px = __shfl(z, j);
    if (first + j < n) x[(first + j) * kVitDim + out] = (sum[i] + b) + Position(grid, py, px, out);
  }
}

// The second LayerNorm includes the attention residual. Keep the residual
// and both reductions in FP32, including nearly constant patch rows.
__global__ void __launch_bounds__(128) Hy4VisLayerNormKernel(
    float* __restrict__ x, const float* __restrict__ branch, const uint16_t* branch_bias,
    const uint16_t* weight, const uint16_t* bias, float* __restrict__ dst) {
  __shared__ float red[4];
  const int base = blockIdx.x * kVitDim;
  float v[9], sum = 0.f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int d = threadIdx.x + 128 * i;
    float f = x[base + d];
    if (branch) {
      f += branch[base + d] + Fp16ToFloat(branch_bias[d]);
      x[base + d] = f;
    }
    v[i] = f;
    sum += f;
  }
  const float mean = BlockSum<128>(sum, red) / kVitDim;
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    v[i] -= mean;
    var += v[i] * v[i];
  }
  const float inv = rsqrtf(BlockSum<128>(var, red) / kVitDim + kEps);
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int d = threadIdx.x + 128 * i;
    dst[base + d] = v[i] * inv * Fp16ToFloat(weight[d]) + Fp16ToFloat(bias[d]);
  }
}

// The ViT uses learned positions only. Add the Q/K/V biases, without RoPE.
// Q and K are [head, padded rows, 80]. Transpose V in 16-row panels.
// Clear the tail explicitly: even a zero probability cannot suppress a stale NaN.
__global__ void __launch_bounds__(128) Hy4VisPackQkvKernel(
    const float* __restrict__ src, const uint16_t* bq, const uint16_t* bk, const uint16_t* bv,
    int first, int rows, int padded, uint16_t* __restrict__ packed) {
  __shared__ uint16_t trans[16][kHeadPad + 2];
  const int h = blockIdx.y, r0 = blockIdx.x * 16;
  const int base = (h * padded + first + r0) * kHeadPad;
  const int plane = kVitHeads * padded * kHeadPad;
#pragma unroll 2
  for (int j = 0; j < 16 * kHeadPad / 128; ++j) {
    const int i = threadIdx.x + j * 128;
    const int r = i / kHeadPad, d = i % kHeadPad, c = h * kVitHeadDim + d;
    uint16_t q = 0, k = 0, v = 0;
    if (r0 + r < rows && d < kVitHeadDim) {
      const int off = (r0 + r) * kVitDim + c;
      q = Fp16FromFloat(src[off] + Fp16ToFloat(bq[c]));
      k = Fp16FromFloat(src[off + rows * kVitDim] + Fp16ToFloat(bk[c]));
      v = Fp16FromFloat(src[off + 2 * rows * kVitDim] + Fp16ToFloat(bv[c]));
    }
    packed[base + i] = q;
    packed[plane + base + i] = k;
    trans[r][d] = v;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 16 * kHeadPad / 128; ++j) {
    const int i = threadIdx.x + j * 128;
    packed[2 * plane + base + i] = trans[i % 16][i / 16];
  }
}

// A workgroup holds 64 queries and a shared 16-key K/V panel in 15 KiB.
// Compute K Q^T and V^T P, so lanes j and j+16 own one query (even and odd
// keys). Only those two lanes exchange probabilities and normalization state.
__global__ void __launch_bounds__(128) Hy4VisBidirectionalAttnKernel(
    const H16* __restrict__ packed, int n, int padded, int first, float* __restrict__ out) {
  __shared__ H16 q[64 * kFragments], k[16 * kFragments], v[16 * kFragments];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int h = blockIdx.y, q0 = first + blockIdx.x * 64;
  const int plane = kVitHeads * padded * kFragments;
  const H16* head = packed + h * padded * kFragments;
  const int column = lane & 15, odd = lane >> 4;
  const int qr = wave * 16 + column;
  for (int i = tid; i < 64 * kFragments; i += 128)
    q[i] = q0 * kFragments + i < padded * kFragments ? head[q0 * kFragments + i] : H16{};

  constexpr float scale = .11785113019775792f * 1.4426950408889634f;  // log2(e) / sqrt(72)
  float peak = -INFINITY, denom = 0.f;
  F8 value[kFragments] = {};
  for (int key = 0; key < n; key += 16) {
    if (tid < 16 * kFragments) {
      k[tid] = head[plane + key * kFragments + tid];
      v[tid] = head[2 * plane + key * kFragments + tid];
    }
    __syncthreads();
    F8 score = {};
#pragma unroll
    for (int t = 0; t < kFragments; ++t) {
      score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k[column * kFragments + t], q[qr * kFragments + t], score);
      // Clang 24 otherwise keeps four pairs of fragments live at once.
      __builtin_amdgcn_sched_barrier(0);
    }
    float next = peak;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      score[i] = key + 2 * i + odd < n ? score[i] * scale : -INFINITY;
      next = fmaxf(next, score[i]);
    }
    next = fmaxf(next, __shfl_xor(next, 16));
    const float alpha = exp2f(peak - next);
    peak = next;
    float mass = 0.f;
    H16 prob;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float p = exp2f(score[i] - peak), other = __shfl_xor(p, 16);
      prob[2 * i] = _Float16(odd ? other : p);
      prob[2 * i + 1] = _Float16(odd ? p : other);
      mass += p;
    }
    denom = denom * alpha + (mass + __shfl_xor(mass, 16));
#pragma unroll
    for (int t = 0; t < kFragments; ++t) {
      value[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v[t * 16 + column], prob, value[t] * alpha);
      if (t % 2 == 1) __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  }
  if (q0 + qr >= n) return;
  float* dst = out + (q0 + qr - first) * kVitDim + h * kVitHeadDim;
  const float inv = 1.f / denom;
#pragma unroll
  for (int t = 0; t < kFragments; ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = 16 * t + 2 * i + odd;
      if (d < kVitHeadDim) dst[d] = value[t][i] * inv;
    }
  }
}

__global__ void __launch_bounds__(256) Hy4VisMaskGeluKernel(float* y, const uint16_t* bias) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int i = blockIdx.y * kVitInterPad + d;
  // The linear epilogue can leave all 48 padding values untouched.
  if (d >= kVitInter) y[i] = 0.f;
  else y[i] = Gelu(y[i] + Fp16ToFloat(bias[d]));
}

__global__ void __launch_bounds__(128) Hy4VisResidualKernel(float* x, const float* branch, const uint16_t* bias) {
  const int d = blockIdx.x * 128 + threadIdx.x;
  const int i = blockIdx.y * kVitDim + d;
  x[i] += branch[i] + Fp16ToFloat(bias[d]);
}

// Normalize each source patch independently, then unfold 2x2 cells in the
// exact input-channel / dy / dx order of the flattened Conv2d weights.
__global__ void __launch_bounds__(128) Hy4VisRmsUnfoldKernel(
    const float* __restrict__ x, const uint16_t* gamma, int first, int width, uint16_t* __restrict__ cells) {
  __shared__ float red[4];
  const int r = blockIdx.x / 4, quadrant = blockIdx.x % 4, cell = first + r;
  const int row = 2 * (cell / width) + quadrant / 2, col = 2 * (cell % width) + quadrant % 2;
  const auto* src = x + (row * 2 * width + col) * kVitDim;
  float a[9], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    a[i] = src[threadIdx.x + i * 128];
    ss += a[i] * a[i];
  }
  const float inv = rsqrtf(BlockSum<128>(ss, red) / kVitDim + kEps);
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int d = threadIdx.x + i * 128;
    cells[r * kMergeWidth + 4 * d + quadrant] = Fp16FromFloat(a[i] * inv * Bf16(gamma[d]));
  }
}

// Both dense convolutions reduce over 4608 half values. A wave computes
// 32 cells x 32 outputs. Keep F.conv2d and F.gelu's FP16 output boundaries.
template<bool First>
__global__ void __launch_bounds__(128) Hy4VisMergeConvKernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* bias, int rows,
    uint16_t* __restrict__ mid, int first, int width, int stride, const uint16_t* newline, float* __restrict__ out) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int r0 = blockIdx.x * 64 + (wave >> 1) * 32, c0 = blockIdx.y * 64 + (wave & 1) * 32 + (lane & 15);
  if (r0 >= rows) return;
  F8 acc[2][2] = {};
#pragma unroll 1
  for (int i = 0; i < kMergeWidth; i += 16) {
    const H16 a = Load16(x + min(r0 + (lane & 15), rows - 1) * kMergeWidth + i);
    const H16 b = Load16(x + min(r0 + 16 + (lane & 15), rows - 1) * kMergeWidth + i);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const H16 wt = Load16(w + (c0 + c * 16) * kMergeWidth + i);
      acc[0][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, wt, acc[0][c]);
      acc[1][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, wt, acc[1][c]);
    }
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = r0 + j * 16 + i * 2 + (lane >> 4);
      if (r >= rows) continue;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int d = c0 + 16 * c;
        const float f = RoundH(acc[j][c][i] + Fp16ToFloat(bias[d]));
        if constexpr (First) {
          mid[r * kMergeWidth + d] = Fp16FromFloat(Gelu(f));
        } else {
          const int cell = first + r;
          auto* dst = out + (cell + cell / width) * stride;
          dst[d] = f;
          if (cell % width == width - 1) dst[stride + d] = Fp16ToFloat(newline[d]);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256) Hy4VisScatterKernel(
    const float* __restrict__ embeddings, int stride, const int32_t* image_rows, const int32_t* tokens,
    float* __restrict__ streams, int pitch) {
  const int r = blockIdx.y, source = image_rows[r];
  if (source < 0 || tokens[r] != kImage) return;
  const int d = blockIdx.x * 256 + threadIdx.x;
  const float x = embeddings[size_t(source) * stride + d];
#pragma unroll
  for (int s = 0; s < kHcMult; ++s) streams[r * pitch + s * kHidden + d] = x;
}

template<class T = float>
T* At(const Hy4Workspace& ws, Hy4Region region) {
  return reinterpret_cast<T*>(ws.base + region.offset);
}

int PatchCount(const Hy4VisionPass& p) {
  if (p.grid_h <= 0 || p.grid_w <= 0 || (p.grid_h | p.grid_w) & 1 || p.grid_h > kVitGrid * kVitGrid / p.grid_w)
    throw std::invalid_argument("Hy4.1: invalid patch grid");
  const int n = p.grid_h * p.grid_w;
  if (!p.workspace.base || p.workspace.layout.vision_hidden.bytes < n * kVitDim * sizeof(float))
    throw std::invalid_argument("Hy4.1: missing vision workspace");
  return n;
}

int EmbeddingStride(const Hy4WorkspaceLayout& w) {
  if (w.vision_embeddings.stride_bytes < kHidden * sizeof(float) || w.vision_embeddings.stride_bytes % sizeof(float))
    throw std::invalid_argument("Hy4.1: invalid image embedding stride");
  return int(w.vision_embeddings.stride_bytes / sizeof(float));
}
}  // namespace

void RunHy4VisionPatchEmbedTu(const Hy4DeviceVisionWeights& weights, const Hy4VisionPass& p) {
  const int n = PatchCount(p);
  if (!p.pixels_f16 || !weights.patch.weight.weight_f16 || !weights.patch.bias_f16 || !weights.position_bf16)
    throw std::invalid_argument("Hy4.1: missing image or patch weights");
  // F.interpolate copies a native grid. Otherwise use its explicit scale
  // factor (size + 0.1) / 128, not the ratio of rounded output dimensions.
  const bool native = p.grid_h == kVitGrid && p.grid_w == kVitGrid;
  const float inv_h = native ? 1.f : float(kVitGrid / (p.grid_h + .1));
  const float inv_w = native ? 1.f : float(kVitGrid / (p.grid_w + .1));
  Hy4VisPatchEmbedKernel<<<dim3((n + 15) / 16, kVitDim / 64), 128, 0, p.stream>>>(
      p.pixels_f16, weights.patch.weight.weight_f16, weights.patch.bias_f16, weights.position_bf16 + kVitDim,
      n, p.grid_w, inv_h, inv_w, At(p.workspace, p.workspace.layout.vision_hidden));
  HIP_OK(hipGetLastError());
}

void RunHy4VisionLayerTu(const Hy4DeviceVisionLayer& layer, const Hy4VisionPass& p) {
  const int n = PatchCount(p), padded = (n + 15) / 16 * 16;
  const auto& ws = p.workspace;
  const auto& w = ws.layout;
  const Hy4LinearScratch scratch{At<uint16_t>(ws, w.vision_linear_in), At(ws, w.vision_partial),
                                 w.vision_linear_in.bytes, w.vision_partial.bytes};
  float* x = At(ws, w.vision_hidden);
  uint16_t* packed = At<uint16_t>(ws, w.vision_qkv);
  // Before perceive, the 4608-wide merge tile holds four 1152-wide panels.
  float* tile = At(ws, w.vision_merge);
  float* mid = At(ws, w.vision_tile);
  auto project = [&](const Hy4DeviceAffine& a, const float* src, int rows, float* dst) {
    RunHy4DeviceLinearTu(a.weight, src, rows, a.weight.in_dim, dst, a.weight.out_dim, scratch, p.exact_mode, p.stream);
  };
  for (int first = 0; first < n; first += kVisionTileRows) {
    const int rows = std::min(n - first, kVisionTileRows);
    const int panel = rows * kVitDim;
    Hy4VisLayerNormKernel<<<rows, 128, 0, p.stream>>>(x + first * kVitDim, nullptr, nullptr,
                                                      layer.input_norm_f16, layer.input_bias_f16, tile);
    HIP_OK(hipGetLastError());
    project(layer.q, tile, rows, tile + panel);
    project(layer.k, tile, rows, tile + 2 * panel);
    project(layer.v, tile, rows, tile + 3 * panel);
    Hy4VisPackQkvKernel<<<dim3((rows + 15) / 16, kVitHeads), 128, 0, p.stream>>>(
        tile + panel, layer.q.bias_f16, layer.k.bias_f16, layer.v.bias_f16, first, rows, padded, packed);
    HIP_OK(hipGetLastError());
  }
  // Every query must see all K/V tiles, including those later in the image.
  for (int first = 0; first < n; first += kVisionTileRows) {
    const int rows = std::min(n - first, kVisionTileRows);
    float* residual = x + first * kVitDim;
    float* branch = tile + rows * kVitDim;
    Hy4VisBidirectionalAttnKernel<<<dim3((rows + 63) / 64, kVitHeads), 128, 0, p.stream>>>(
        reinterpret_cast<const H16*>(packed), n, padded, first, tile);
    HIP_OK(hipGetLastError());
    project(layer.o, tile, rows, branch);
    Hy4VisLayerNormKernel<<<rows, 128, 0, p.stream>>>(residual, branch, layer.o.bias_f16,
                                                      layer.mlp_norm_f16, layer.mlp_bias_f16, tile);
    HIP_OK(hipGetLastError());
    project(layer.up, tile, rows, mid);
    Hy4VisMaskGeluKernel<<<dim3(kVitInterPad / 256, rows), 256, 0, p.stream>>>(mid, layer.up.bias_f16);
    HIP_OK(hipGetLastError());
    project(layer.down, mid, rows, branch);
    Hy4VisResidualKernel<<<dim3(kVitDim / 128, rows), 128, 0, p.stream>>>(residual, branch, layer.down.bias_f16);
    HIP_OK(hipGetLastError());
  }
}

void RunHy4VisionMergeTu(const Hy4DeviceVisionWeights& weights, const Hy4VisionPass& p) {
  const int cells = PatchCount(p) / 4, width = p.grid_w / 2;
  const auto& w = p.workspace.layout;
  const int stride = EmbeddingStride(w);
  if (!p.embeddings || !weights.merge_norm_bf16 || !weights.newline_f16 ||
      !weights.merge_2x2.weight.weight_f16 || !weights.merge_1x1.weight.weight_f16)
    throw std::invalid_argument("Hy4.1: missing perceive weights or output");
  const auto* x = At(p.workspace, w.vision_hidden);
  // One FP32 tile can hold both FP16 convolution inputs, without using the
  // narrower (4352-channel) EXL3 scratch buffer for this 4608-channel adapter.
  auto* unfolded = At<uint16_t>(p.workspace, w.vision_merge);
  auto* mid = unfolded + kVisionTileRows * kMergeWidth;
  for (int first = 0; first < cells; first += kVisionTileRows) {
    const int rows = std::min(cells - first, kVisionTileRows);
    Hy4VisRmsUnfoldKernel<<<rows * 4, 128, 0, p.stream>>>(x, weights.merge_norm_bf16, first, width, unfolded);
    HIP_OK(hipGetLastError());
    Hy4VisMergeConvKernel<true><<<dim3((rows + 63) / 64, kMergeWidth / 64), 128, 0, p.stream>>>(
        unfolded, weights.merge_2x2.weight.weight_f16, weights.merge_2x2.bias_f16, rows,
        mid, 0, 0, 0, nullptr, nullptr);
    HIP_OK(hipGetLastError());
    Hy4VisMergeConvKernel<false><<<dim3((rows + 63) / 64, kHidden / 64), 128, 0, p.stream>>>(
        mid, weights.merge_1x1.weight.weight_f16, weights.merge_1x1.bias_f16, rows,
        nullptr, first, width, stride, weights.newline_f16, p.embeddings);
    HIP_OK(hipGetLastError());
  }
}

void RunHy4VisionEncodeTu(const Hy4DeviceVisionWeights& weights, const Hy4VisionPass& p) {
  RunHy4VisionPatchEmbedTu(weights, p);
  for (const auto& layer : weights.layers) RunHy4VisionLayerTu(layer, p);
  RunHy4VisionMergeTu(weights, p);
}

void RunHy4VisionScatterTu(const float* embeddings, const int32_t* image_rows, const Hy4Pass& p) {
  if (!p.batch.rows) return;
  const auto& w = p.workspace.layout;
  if (p.batch.rows < 0 || p.batch.rows > w.rows || !embeddings || !image_rows || !p.tokens || !p.workspace.base)
    throw std::invalid_argument("Hy4.1: invalid image scatter");
  Hy4VisScatterKernel<<<dim3(kHidden / 256, p.batch.rows), 256, 0, p.stream>>>(
      embeddings, EmbeddingStride(w), image_rows, p.tokens, At(p.workspace, w.streams), w.streams.stride_bytes / sizeof(float));
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::hy4flash
