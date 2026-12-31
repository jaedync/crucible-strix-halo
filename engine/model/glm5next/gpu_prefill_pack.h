#pragma once

#include "gpu_lane_ops.h"
#include "gpu_state.h"
#include "../../gfx1151/fp16_clamp.h"

namespace crucible::glm5next {

__device__ __forceinline__ uint2 Glm5NextPackRound4(const float v[4]) {
  const __half2 a = __floats2half2_rn(v[0], v[1]);
  const __half2 b = __floats2half2_rn(v[2], v[3]);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

// Use the existing DPP butterfly. It has the same stage order as Wht128.
__device__ __forceinline__ uint2 Glm5NextPackFloat4(const float x[4], const __half* suh, int c, int lane) {
  __half scales[4];
  crucible::LinScaleLane(suh, c, scales);
  float v[4];
  crucible::LinInLaneAt(x, scales, v, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= crucible::kHadNorm;
  return Glm5NextPackRound4(v);
}

// W waves stage W rows. A 4-lane group writes one 16-element portion of one row.
// For W=8 each wave writes 256 contiguous bytes within an expert. For W=4 each writes 2 x 128.
// Add 4 uint2 per row to rotate the bank number by 8. The same path handles expert boundaries:
// each 4-lane group takes the source row's own (first, count), even if every row is different.
template <int W, bool Grouped>
__device__ __forceinline__ void Glm5NextPackStoreTile(
    uint2 x, uint2 y, int first, int count, int base, int rows, int width, int tile,
    __half* __restrict__ out, __half* __restrict__ second) {
  static_assert(W == 4 || W == 8);
  __shared__ uint2 data[Grouped ? 2 : 1][W][36];
  __shared__ int2 ranges[W];
  const int wave = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  data[0][wave][lane] = x;
  if constexpr (Grouped) data[1][wave][lane] = y;
  if constexpr (Grouped) {
    if (lane == 0) ranges[wave] = make_int2(first, count);
  }
  __syncthreads();
  const int sr = (lane >> 2) & (W - 1);
  const int row = base + sr;
  if (row >= rows) return;
  const int part = wave + (lane / (4 * W)) * W;
  const int sl = part * 4 + (lane & 3);
  if constexpr (Grouped) {
    const int2 range = ranges[sr];
    first = range.x;
    count = range.y;
  }
  const size_t dst = size_t(first) * width + (size_t(tile * 8 + part) * count + (row - first)) * 16 + (lane & 3) * 4;
  *reinterpret_cast<uint2*>(out + dst) = data[0][sr][sl];
  if constexpr (Grouped) *reinterpret_cast<uint2*>(second + dst) = data[1][sr][sl];
}

// The original GateNorm uses four wave32 reductions, in XOR order 16,8,4,2,1.
// One lane now owns four adjacent values. XOR 16,8,4 becomes 4,2,1 across lanes.
// XOR 2,1 stays inside the lane. Collapse the four sums from left to right, as before.
__device__ __forceinline__ uint2 Glm5NextGatePack4(
    const __half* y, const __half* gate, const float* norm, float eps) {
  float f[4], sq[4], out[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    f[j] = __half2float(y[j]);
    sq[j] = f[j] * f[j];
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sq[j] += LaneXor<4>(sq[j]);
    sq[j] += LaneXor<2>(sq[j]);
    sq[j] += LaneXor<1>(sq[j]);
  }
  const float s = (sq[0] + sq[2]) + (sq[1] + sq[3]);
  const float sum = ((LaneValue<0>(s) + LaneValue<8>(s)) + LaneValue<16>(s)) + LaneValue<24>(s);
  const float inv = rsqrtf(sum * (1.0f / 128.0f) + eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float sig = 1.0f / (1.0f + expf(-__half2float(gate[j])));
    out[j] = crucible::ClampFp16Range((f[j] * inv * (norm ? norm[j] : 1.0f)) * sig);
  }
  return Glm5NextPackRound4(out);
}

struct Glm5NextGatePack {
  const __half* gate;
  const float* norm;
  float eps;
  bool per_head;
};

// Keep the FP16 rounding between the KDA gate and the EXL3 transform. Write
// the consumer layout directly instead of rereading a full [rows, width] tensor.
__global__ void __launch_bounds__(128) Glm5NextGatePackKernel(
    const __half* __restrict__ y, const __half* __restrict__ suh, __half* __restrict__ out,
    int rows, int width, Glm5NextGatePack extra) {
  const int tile = blockIdx.x, base = blockIdx.y * 4;
  const int row = base + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  uint2 p = make_uint2(0, 0);
  if (row < rows) {
    const int c = tile * 128 + lane * 4;
    const size_t off = size_t(row) * width + c;
    const int index = extra.per_head ? lane * 4 : c;
    const uint2 x = Glm5NextGatePack4(y + off, extra.gate + off, extra.norm ? extra.norm + index : nullptr, extra.eps);
    p = crucible::LinInHalfLane(x, *reinterpret_cast<const uint2*>(suh + c), crucible::kHadNorm, lane);
  }
  Glm5NextPackStoreTile<4, false>(p, make_uint2(0, 0), 0, rows, base, rows, width, tile, out, nullptr);
}

__global__ void __launch_bounds__(256) Glm5NextFloatPackKernel(
    const float* __restrict__ src, const __half* __restrict__ suh, __half* __restrict__ out, int rows, int width) {
  const int tile = blockIdx.x, base = blockIdx.y * 8;
  const int row = base + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int c = tile * 128 + lane * 4;
  uint2 p = make_uint2(0, 0);
  if (row < rows) p = Glm5NextPackFloat4(src + size_t(row) * width + c, suh, c, lane);
  Glm5NextPackStoreTile<8, false>(p, make_uint2(0, 0), 0, rows, base, rows, width, tile, out, nullptr);
}

// Round the input once for all eight experts. Each 128-column stripe of
// 4,096 tokens fits in 1 MiB, so expert gathers can reuse the same data.
__global__ void __launch_bounds__(256) Glm5NextMoeStageInputKernel(
    const float* __restrict__ src, __half* __restrict__ stripe, int tokens, int width) {
  const int tile = int(blockIdx.x), t = int(blockIdx.y) * 8 + (int(threadIdx.x) >> 5);
  if (t >= tokens) return;
  const int c = (int(threadIdx.x) & 31) * 4;
  const float* x = src + size_t(t) * width + 128 * tile + c;
  const size_t dst = (size_t(tile) * tokens + t) * 128 + c;
  *reinterpret_cast<uint2*>(stripe + dst) = Glm5NextPackRound4(x);
}

__global__ void __launch_bounds__(256) Glm5NextMoeGroupedTileInKernel(
    const __half* __restrict__ stripe, const Glm5NextDeviceExpert* __restrict__ experts,
    const int* __restrict__ tok_of_row, const int* __restrict__ exp_of_row,
    const int* __restrict__ starts, const int* __restrict__ counts, int rows, int width,
    __half* __restrict__ out_gate, __half* __restrict__ out_up, int tokens) {
  const int tile = blockIdx.y, base = blockIdx.x * 8;
  const int row = base + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  int first = 0, count = 0;
  uint2 gate = make_uint2(0, 0), up = make_uint2(0, 0);
  if (row < rows) {
    const int t = tok_of_row[row], e = exp_of_row[row];
    const int c = tile * 128 + lane * 4;
    first = starts[e];
    count = counts[e];
    const size_t off = (size_t(tile) * tokens + t) * 128 + lane * 4;
    const uint2 x = *reinterpret_cast<const uint2*>(stripe + off);
    const uint2 sg = *reinterpret_cast<const uint2*>(experts[e].gate.suh + c);
    const uint2 su = *reinterpret_cast<const uint2*>(experts[e].up.suh + c);
    gate = crucible::LinInHalfLane(x, sg, crucible::kHadNorm, lane);
    up = crucible::LinInHalfLane(x, su, crucible::kHadNorm, lane);
  }
  Glm5NextPackStoreTile<8, true>(gate, up, first, count, base, rows, width, tile, out_gate, out_up);
}

// Each lane reads all eight routes before the accumulator chain. It handles eight adjacent features.
__global__ void __launch_bounds__(256) Glm5NextMoeGroupedPostTile8Kernel(
    const float* __restrict__ weights, const int* __restrict__ rows, const __half* __restrict__ down,
    const float* __restrict__ shared, int tokens, int width, const float* __restrict__ res,
    const float* __restrict__ post, const __half* __restrict__ current, __half* __restrict__ next) {
  constexpr int V = 8;
  const int t = int(blockIdx.y), c = (int(blockIdx.x) * 256 + int(threadIdx.x)) * V;
  if (t >= tokens || c >= width) return;
  const size_t token = size_t(t) * width + c;
  const size_t stream = size_t(t) * 4 * width + c;
  using HalfVec = _Float16 __attribute__((ext_vector_type(V)));
  HalfVec d[8], s[4];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int r = rows[t * 8 + k];
    d[k] = *reinterpret_cast<const HalfVec*>(down + size_t(r) * width + c);
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) s[m] = *reinterpret_cast<const HalfVec*>(current + stream + size_t(m) * width);
  float u[V];
#pragma unroll
  for (int j = 0; j < V; ++j) u[j] = shared ? shared[token + j] : 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float w = weights[t * 8 + k];
#pragma unroll
    for (int j = 0; j < V; ++j) u[j] = fmaf(w, float(d[k][j]), u[j]);
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    alignas(16) __half out[V];
#pragma unroll
    for (int j = 0; j < V; ++j) {
      float x = post[t * 4 + m] * u[j];
#pragma unroll
      for (int i = 0; i < 4; ++i) x = fmaf(res[t * 16 + i * 4 + m], float(s[i][j]), x);
      out[j] = __float2half_rn(crucible::ClampFp16Range(x));
    }
    *reinterpret_cast<HalfVec*>(next + stream + size_t(m) * width) = *reinterpret_cast<const HalfVec*>(out);
  }
}

}  // namespace crucible::glm5next
