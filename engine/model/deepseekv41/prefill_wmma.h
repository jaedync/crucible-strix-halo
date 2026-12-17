// Packed EXL3 prefill. A wave consumes all 16 rows of one input tile contiguously.
#pragma once

#include "../../exl3/prefill_linear.h"
#include "gpu_kernels.h"
#include "prefill_policy.h"

namespace crucible::deepseekv41 {

constexpr int kDsv41RouteRows = kDsv41RouteRowsSmall;
constexpr int kDsv41RouteExperts = 512;  // Dsv41MoeGateKernel's score array

// Each extra 16 rows reuses the decoded fragment, but consumes eight more accumulators per column tile.
// Dsv41RouteHeightFor (prefill_policy.h) holds the silicon-measured switch point.
inline int Dsv41RouteHeight(int k, int slots, int experts) {
  return Dsv41RouteHeightFor(Dsv41MoeWidths::FastWidth(k), slots, experts);
}

// The first tile for each active expert needs one row. Additional tiles need a full tile of rows.
inline int Dsv41RouteTileCapacity(int slots, int experts, int height = kDsv41RouteRows) {
  const int active = std::min(slots, experts);
  return active + (slots - active) / height;
}

// Scatter can permute rows within an expert. Restore token and rank before the reduction.
// The gate marks missing ranks with -1. Put them after the last tile, with complemented
// slot numbers so packing can zero their outputs without reading expert weights.
__global__ void __launch_bounds__(256) Dsv41GroupRoutesKernel(
    const int* __restrict__ ids, int slots, int experts, int* __restrict__ order,
    Dsv41MoeWmmaBucket* __restrict__ tasks, int capacity, int height) {
  __shared__ int count[kDsv41RouteExperts];
  __shared__ int start[kDsv41RouteExperts + 1];
  __shared__ int tile[kDsv41RouteExperts + 1];
  const int tid = threadIdx.x;
  for (int e = tid; e < experts; e += 256) count[e] = 0;
  __syncthreads();
  for (int i = tid; i < slots; i += 256) {
    const int e = ids[i];
    if (e >= 0 && e < experts) atomicAdd(&count[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int offset = 0, next = 0;
    for (int e = 0; e < experts; ++e) {
      start[e] = offset;
      offset += count[e];
      tile[e] = next;
      next += (count[e] + height - 1) / height;
    }
    start[experts] = offset;
    tile[experts] = next;
  }
  __syncthreads();
  for (int e = tid; e < experts; e += 256) {
    for (int i = 0; i < count[e]; i += height) {
      tasks[tile[e] + i / height] = {e, start[e] + i, min(height, count[e] - i)};
    }
  }
  for (int t = tile[experts] + tid; t < capacity; t += 256) tasks[t] = {-1, 0, 0};
  __syncthreads();
  for (int i = tid; i < slots; i += 256) {
    const int e = ids[i];
    const bool valid = e >= 0 && e < experts;
    order[atomicAdd(&start[valid ? e : experts], 1)] = valid ? i : ~i;
  }
}

__device__ __forceinline__ void Dsv41PackLane(const float (&x)[4], const __half* scales,
                                               int col, int row, int rows, __half* dst) {
  __half sc[4];
  float v[4];
  LinScaleLane(scales, col, sc);
  LinInLane<false, true>(x, sc, v);
  dst += PackedIndex(row, col, rows);
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * kHadNorm);
}

// Pack gate and up together, then fold the weighted activation into the down transform.
// The two BF16 conversions are part of the model, not scratch precision choices.
template <bool Down>
__global__ void __launch_bounds__(256) Dsv41PackRoutesKernel(
    const Dsv41DeviceExpert* __restrict__ experts, const int* __restrict__ ids,
    const int* __restrict__ order, const float* __restrict__ src, const float* __restrict__ up,
    const float* __restrict__ weights, int slots, int topk, int dim, float limit,
    __half* __restrict__ a, __half* __restrict__ b, float* __restrict__ exp_out) {
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int blocks = dim >> 7;
  const int row = w / blocks;
  if (row >= slots) return;
  const int slot = __builtin_amdgcn_readfirstlane(order[row]);
  const int col = (w % blocks) * 128 + (threadIdx.x & 31) * 4;
  if (slot < 0) {
    if constexpr (!Down) {
      auto* dst = reinterpret_cast<uint16_t*>(exp_out) + static_cast<size_t>(~slot) * dim + col;
      for (int i = 0; i < 4; ++i) dst[i] = 0;
    }
    return;
  }
  const int e = __builtin_amdgcn_readfirstlane(ids[slot]);
  const size_t base = static_cast<size_t>(Down ? slot : slot / topk) * dim + col;
  float x[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if constexpr (Down) {
      x[i] = Dsv41Bf16BitsToF32(reinterpret_cast<const uint16_t*>(src)[base + i]);
      float u = Dsv41Bf16BitsToF32(reinterpret_cast<const uint16_t*>(up)[base + i]);
      if (limit > 0) {
        u = fminf(fmaxf(u, -limit), limit);
        x[i] = fminf(x[i], limit);
      }
      const float silu = x[i] / (1.0f + __expf(-x[i]));
      x[i] = Dsv41RoundBf16(weights[slot] * silu * u);
    } else {
      x[i] = src[base + i];
    }
  }
  const auto& ex = experts[e];
  Dsv41PackLane(x, Down ? ex.w2.in_scale : ex.w1.in_scale, col, row, slots, a);
  if constexpr (!Down) Dsv41PackLane(x, ex.w3.in_scale, col, row, slots, b);
}

// Reuse the 128-column WMMA body. Each wave owns two column tiles. Recycle its
// exchange space for a full WHT block only after every wave finishes the GEMM.
template <int K, int RM, bool Routed>
__device__ __forceinline__ void Dsv41PackedProject(const Dsv41DeviceLinear& lin, const __half* x,
    int rows, int first, int end, const int* order, int stride, bool round, float* out, float* stage) {
  const int b0 = blockIdx.x * 8;
  const Exl3GemmJob job{Dsv41UniformPtr(lin.tiles), x, nullptr, nullptr, lin.in_dim, lin.out_dim, end, 1, K, rows, 0};
  const Exl3GemmItem item{0, 0, first, b0};
  GemmF8 accum[2 * RM];
  if constexpr (Routed && Dsv41ExpertColumn::Supports(K)) {
    // Both blocks belong to the same stripe because the wave starts at an even block.
    const int b = b0 + 2 * __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const auto column = Dsv41ExpertLayout<K>(lin, b, lin.in_dim >> 4, lin.out_dim);
    PrefillWideBody<K, RM, 2, true, Routed, true>(job, item, reinterpret_cast<uint32_t*>(stage), accum, column);
  } else {
    PrefillWideBody<K, RM, 2, true, Routed, true>(job, item, reinterpret_cast<uint32_t*>(stage), accum);
  }
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col = b0 * 16 + lane * 4;
  __half sc[4];
  LinScaleLane(Dsv41UniformPtr(lin.out_scale), col, sc);
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int r0 = first + r * 16;
    if (r0 >= end) break;
    GemmGroupSync();
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int z = 0; z < 8; ++z)
        stage[(2 * z + (lane >> 4)) * kFusedPad + (wave * 2 + n) * 16 + (lane & 15)] = accum[n * RM + r][z];
    }
    GemmGroupSync();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int lr = wave * 4 + j;
      if (r0 + lr >= end) break;
      const int row = Routed ? order[r0 + lr] : r0 + lr;
      float v[4];
      LinOutLane<true>(stage + lr * kFusedPad + lane * 4, sc, v);
      const size_t base = static_cast<size_t>(row) * stride + col;
      if constexpr (Routed) {
        auto* dst = reinterpret_cast<uint16_t*>(out) + base;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = Dsv41F32ToBf16Bits(v[i]);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) out[base + i] = round ? Dsv41RoundBf16(v[i]) : v[i];
      }
    }
  }
}

template <int K, int Height = kDsv41RouteRows>
__global__ void __launch_bounds__(128) Dsv41RouteProjectKernel(
    const Dsv41DeviceExpert* __restrict__ experts, const Dsv41MoeWmmaBucket* __restrict__ tasks,
    const int* __restrict__ order, const __half* __restrict__ x, int slots, int kind, float* __restrict__ out) {
  const auto tile = tasks[blockIdx.y];
  constexpr int min_rows = Height == kDsv41RouteRows ? 0 : kDsv41RouteRows;
  if (tile.count <= min_rows || tile.count > Height) return;
  const auto& ex = experts[tile.expert_id];
  const auto& lin = kind == 0 ? ex.w1 : (kind == 1 ? ex.w3 : ex.w2);
  alignas(16) __shared__ float stage[16 * kFusedPad];
  auto project = [&]<int Width>() {
    Dsv41PackedProject<Width, Height / 16, true>(lin, x, slots, tile.start, tile.start + tile.count,
                                                order, lin.out_dim, true, out, stage);
  };
  if constexpr (K != 0) {
    project.template operator()<K>();
  } else {
    // Each grouped tile contains one expert. Dispatch once per workgroup rather
    // than launching a full grid of mostly empty tasks for every possible K.
    switch (__builtin_amdgcn_readfirstlane(lin.exl3_k)) {
      case 1: project.template operator()<1>(); break;
      case 15: project.template operator()<15>(); break;
      case 2: project.template operator()<2>(); break;
      case 25: project.template operator()<25>(); break;
      case 3: project.template operator()<3>(); break;
      case 35: project.template operator()<35>(); break;
      case 4: project.template operator()<4>(); break;
    }
  }
}

// All routed projections round to BF16 before the next operator. Preserve
// the original FP32 rank order on expansion, including missing ranks.
__global__ void __launch_bounds__(256) Dsv41PackedReduceKernel(
    const uint16_t* __restrict__ values, const float* __restrict__ shared, int rows, int topk, int dim,
    float* __restrict__ out) {
  const int col = 4 * (blockIdx.x * 256 + threadIdx.x);
  if (col >= dim) return;
  for (int row = blockIdx.y; row < rows; row += gridDim.y) {
    float v[4] = {};
    for (int k = 0; k < topk; ++k) {
      const auto* src = values + (static_cast<size_t>(row) * topk + k) * dim + col;
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] += Dsv41Bf16BitsToF32(src[i]);
    }
    const size_t base = static_cast<size_t>(row) * dim + col;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (shared) v[i] += shared[base + i];
      out[base + i] = Dsv41RoundBf16(v[i]);
    }
  }
}

// Per-row heterogeneous rank count reduction for grouped MoE on mixed-route batches.
__global__ void __launch_bounds__(256) Dsv41PackedReduceMixedKernel(
    const uint16_t* __restrict__ values, const float* __restrict__ shared, int rows, int batch_topk,
    Dsv41RowMoeRouteArgs routes, int row_offset, int dim, float* __restrict__ out) {
  const int col = 4 * (blockIdx.x * 256 + threadIdx.x);
  if (col >= dim) return;
  for (int row = blockIdx.y; row < rows; row += gridDim.y) {
    if (row_offset + row >= kDsv41MaxBatchRows) continue;
    const int rk = static_cast<int>(routes.topk[row_offset + row]);
    float v[4] = {};
    for (int k = 0; k < rk; ++k) {
      const auto* src = values + (static_cast<size_t>(row) * batch_topk + k) * dim + col;
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] += Dsv41Bf16BitsToF32(src[i]);
    }
    const size_t base = static_cast<size_t>(row) * dim + col;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (shared) v[i] += shared[base + i];
      out[base + i] = Dsv41RoundBf16(v[i]);
    }
  }
}

// The output projection consumes groups of four scalars per lane. Eight
// neighboring lanes share one FP8 scale. Keep the same E4M3 ties and clamps.
__device__ __forceinline__ void Dsv41QuantPackGroup(float (&x)[4]) {
  float peak = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
  for (int step = 4; step; step >>= 1) peak = fmaxf(peak, __shfl_xor(peak, step, 8));
  const float scale = Dsv41FastRoundPow2Scale(fmaxf(1e-4f, peak) * (1.0f / 448.0f));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float value = fminf(fmaxf(x[i] / scale, -448.0f), 448.0f);
    // Round the magnitude to three fraction bits. A carry also rounds the exponent.
    const unsigned bits = __float_as_uint(fabsf(value));
    const float normal = __uint_as_float((bits + 0x7ffffu + ((bits >> 20) & 1u)) & 0xfff00000u);
    const float sub = rintf(fabsf(value) * 512.0f) * (1.0f / 512.0f);
    x[i] = Dsv41RoundBf16(copysignf(fabsf(value) < 0.015625f ? sub : normal, value) * scale);
  }
}

// The FP16 Engram projection and EXL3 projections use the same packed A layout.
// Grouped wo_a reads interleaved heads and writes interleaved ranks directly.
template <bool Exl3, bool Quantize = false>
__global__ void __launch_bounds__(256) Dsv41PackDenseKernel(
    Dsv41DeviceLinear lin, const Dsv41DeviceLinear* groups, int count, const float* src, int rows, __half* dst) {
  const int group = blockIdx.y;
  const int width = lin.in_dim;
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int row = w / (width / 128);
  if (row >= rows) return;
  const int col = (w % (width / 128)) * 128 + (threadIdx.x & 31) * 4;
  const float* data = src + (static_cast<size_t>(row) * count + group) * width + col;
  dst += static_cast<size_t>(group) * rows * width;
  if constexpr (Exl3) {
    float x[4] = {data[0], data[1], data[2], data[3]};
    if constexpr (Quantize) Dsv41QuantPackGroup(x);
    Dsv41PackLane(x, groups ? groups[group].in_scale : lin.in_scale, col, row, rows, dst);
  } else {
    dst += PackedIndex(row, col, rows);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half(data[i]);
  }
}

constexpr int kDsv41DenseRows = 128;

// One instantiation per EXL3 width: a K=6 branch inside the K=5 body would raise its register count and
// spill (exl3/prefill_linear.h notes 544 B scratch for a mixed K3..6 body). Weight loads keep aux=0 because
// all 128-row tiles of a column block reuse the same weight tiles through L2 and MALL.
template <int K>
__global__ void __launch_bounds__(128) Dsv41DenseProjectKernel(
    Dsv41DeviceLinear lin, const Dsv41DeviceLinear* groups, int count, const __half* x, int rows,
    bool round, float* out) {
  static_assert(Dsv41PackedDenseWidth(K), "packed dense prefill supports EXL3 K=5 and K=6");
  const int group = blockIdx.z;
  if (groups) lin = groups[group];
  const int first = blockIdx.y * kDsv41DenseRows;
  alignas(16) __shared__ float stage[16 * kFusedPad];
  Dsv41PackedProject<K, kDsv41DenseRows / 16, false>(lin, x + static_cast<size_t>(group) * rows * lin.in_dim,
      rows, first, rows, nullptr, count * lin.out_dim, round, out + group * lin.out_dim, stage);
}

// Reuse one weight fragment over eight row tiles. Pack A once instead of
// converting it for every output block, without retaining a second weight copy.
__global__ void __launch_bounds__(128) Dsv41F16ProjectKernel(
    const __half* __restrict__ x, const __half* __restrict__ weights, int rows, int width, int cols,
    bool round, float* __restrict__ dst) {
  constexpr int RM = kDsv41DenseRows / 16;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int col = (blockIdx.y * 4 + wave) * 32 + (lane & 15);
  const int first = blockIdx.x * kDsv41DenseRows;
  const auto a = StreamRsrc(reinterpret_cast<const uint32_t*>(x), rows * width * 2u);
  const auto b = StreamRsrc(reinterpret_cast<const uint32_t*>(weights), cols * width * 2u);
  GemmF8 acc[2][RM] = {};
  for (int k = 0; k < width / 16; ++k) {
    const auto b0 = GemmAFragment<false>(b, col * width * 2u, k, nullptr, 0);
    const auto b1 = GemmAFragment<false>(b, (col + 16) * width * 2u, k, nullptr, 0);
#pragma unroll
    for (int r = 0; r < RM; ++r) {
      const int row = first + 16 * r + (lane & 15);
      const auto af = GemmAFragment<false>(a, row * 32, k, nullptr, 0, rows * 32);
      acc[0][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b0, acc[0][r]);
      acc[1][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b1, acc[1][r]);
    }
  }
#pragma unroll
  for (int r = 0; r < RM; ++r) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = first + 16 * r + 2 * z + (lane >> 4);
      if (row >= rows) continue;
      float* p = dst + static_cast<size_t>(row) * cols + col;
      p[0] = round ? Dsv41RoundBf16(acc[0][r][z]) : acc[0][r][z];
      p[16] = round ? Dsv41RoundBf16(acc[1][r][z]) : acc[1][r][z];
    }
  }
}

// FP32 HC projections retain the reference lane order. Share input and weight
// loads across a small outer product instead of issuing one block per output.
__global__ void __launch_bounds__(256) Dsv41HcTileKernel(const float* __restrict__ x,
    const float* __restrict__ fn, int rows, int dim, float eps, float* __restrict__ part, float* __restrict__ inv) {
  constexpr int R = 4, C = 6;
  const int tid = threadIdx.x;
  const int first = blockIdx.y * R;
  const int col = blockIdx.x * C;
  const int n = dim;  // Four streams pack into dim float4 values.
  float acc[R][C] = {}, sq[R] = {};
  __shared__ float partial[(C + 1) * R][8];
  for (int i = tid; i < n; i += 256) {
    float4 a[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const auto v = reinterpret_cast<const float4*>(x)[min(first + r, rows - 1) * n + i];
      a[r] = v;
      if (!col) sq[r] = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq[r]))));
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const auto w = reinterpret_cast<const float4*>(fn)[(col + c) * n + i];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const auto v = a[r];
        acc[r][c] = fmaf(v.x, w.x, fmaf(v.y, w.y, fmaf(v.z, w.z, fmaf(v.w, w.w, acc[r][c]))));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int c = 0; c <= C; ++c) {
      const float total = Dsv41WaveSum(c == C ? sq[r] : acc[r][c]);
      if ((tid & 31) == 0) partial[r * (C + 1) + c][tid >> 5] = total;
    }
  }
  __syncthreads();
  const int row = first + tid / (C + 1), mix = tid % (C + 1);
  if (tid < R * (C + 1) && row < rows) {
    float sum = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += partial[tid][w];
    if (mix < C) part[row * 24 + col + mix] = sum;
    else if (!col) inv[row] = rsqrtf(sum / static_cast<float>(4 * dim) + eps);
  }
}

// Keep each router logit's original FP32 FMA sequence. Reuse every input and
// weight fragment across a small row-by-column tile in one wave.
__global__ void __launch_bounds__(128) Dsv41RouterTileKernel(const float* __restrict__ x,
    const __half* __restrict__ weights, int rows, int width, int cols, float* __restrict__ out) {
  constexpr int R = 6, C = 4;
  const int lane = threadIdx.x & 31;
  const int c0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * C;
  const int r0 = blockIdx.y * R;
  if (c0 >= cols) return;
  float acc[R][C] = {};
  for (int i = 8 * lane; i < width; i += 256) {
    float4 a[R][2];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const auto* src = reinterpret_cast<const float4*>(x + min(r0 + r, rows - 1) * width + i);
      a[r][0] = src[0];
      a[r][1] = src[1];
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const uint4 b = *reinterpret_cast<const uint4*>(weights + (c0 + c) * width + i);
      const auto* h = reinterpret_cast<const __half2*>(&b);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 u = __half22float2(h[2 * k]), v = __half22float2(h[2 * k + 1]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const float4 a4 = a[r][k];
          float val = fmaf(a4.x, u.x, acc[r][c]);
          val = fmaf(a4.y, u.y, val);
          val = fmaf(a4.z, v.x, val);
          acc[r][c] = fmaf(a4.w, v.y, val);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float result = Dsv41WaveSum(acc[r][c]);
      if (lane == 0 && r0 + r < rows) out[(r0 + r) * cols + c0 + c] = result;
    }
  }
}

}  // namespace crucible::deepseekv41
