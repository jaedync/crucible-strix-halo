// Packed expert decode. Preserve the FP32 lane order of the expanded reference.
#pragma once

#include "gpu_arena.h"
#include "gpu_expert_groups.h"
#include "../../exl3/exl3.h"

namespace crucible::inkling2 {

// Align the two mantissas to the half mantissa. Exact powers of two adjust the
// exponent biases after widening. This includes the smallest subnormal and -0.
__device__ __forceinline__ float DevE4M3(unsigned b) {
  const unsigned bits = ((b & 128) << 8) | ((b & 127) << 7);
  return (b & 127) == 127 ? __uint_as_float(0x7fc00000u)
                          : __half2float(__ushort_as_half(bits)) * 256.0f;
}

__device__ __forceinline__ float DevE2M1(unsigned b) {
  const unsigned bits = ((b & 8) << 12) | ((b & 7) << 9);
  return __half2float(__ushort_as_half(bits)) * 16384.0f;
}

__device__ __forceinline__ float DevE8M0(unsigned b) {
  // 2^-127 is subnormal in FP32. OCP reserves 255 for NaN.
  return __uint_as_float(b == 0 ? 0x00400000u : b == 255 ? 0x7fc00000u : b << 23);
}

template <bool Nv>
__global__ void __launch_bounds__(256) InklingBlockFpKernel(
    DeviceBlockFp weights, const float* __restrict__ x, const int* __restrict__ ids,
    int top_k, int in, int out, bool down, float* __restrict__ y) {
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (o >= out) return;
  const int slot = blockIdx.y;
  const int e = ids[slot];
  // w13 interleaves gate/up. Map the output row, not the weights.
  const int row = down ? o : (o < out / 2 ? 2 * o : 2 * (o - out / 2) + 1);
  const size_t offset = (size_t(e) * out + row) * in;
  const float* src = x + size_t(down ? slot : slot / top_k) * in;
  const uint8_t* w = weights.values + offset / (Nv ? 2 : 1);
  const uint8_t* scales = weights.scales + offset / (Nv ? 16 : 32);
  const float outer = Nv ? weights.outer[e] : 1.0f;
  float acc = 0;
#pragma unroll 4
  for (int i = lane; i < in; i += 32) {
    float value;
    if constexpr (Nv) {
      const unsigned code = w[i >> 1] >> ((lane & 1) * 4);
      value = (DevE2M1(code) * DevE4M3(scales[i >> 4])) * outer;
    } else {
      value = DevE4M3(w[i]) * DevE8M0(scales[i >> 5]);
    }
    acc += src[i] * value;
  }
  const float sum = crucible::WaveSum(acc);
  if (!lane) y[size_t(slot) * out + o] = sum;
}

// Wave shuffles restore the dense FMA order after each contiguous load.
template <bool Nv, int Rows>
__device__ __forceinline__ void BlockFpTile(
    DeviceBlockFp weights, const float* __restrict__ x, int e, int slot, int src_row,
    int in, int out, bool down, float* __restrict__ y) {
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int row = down ? o : (o < out / 2 ? 2 * o : 2 * (o - out / 2) + 1);
  const size_t offset = (size_t(e) * out + row) * in;
  const float* src = x + size_t(src_row) * in;
  const uint8_t* w = weights.values + offset / (Nv ? 2 : 1);
  const uint8_t* scales = weights.scales + offset / (Nv ? 16 : 32);
  const float outer = Nv ? weights.outer[e] : 1.0f;
  float acc[Rows] = {};
#if __clang_major__ >= 24  // Clang 22 cannot unroll the outer tile loop.
#pragma unroll 2
#endif
  for (int i = 0; i < in; i += 128) {
    unsigned codes, lo, hi = 0;
    if constexpr (Nv) {
      codes = reinterpret_cast<const uint16_t*>(w + i / 2)[lane];
      lo = reinterpret_cast<const uint32_t*>(scales + i / 16)[0];
      hi = reinterpret_cast<const uint32_t*>(scales + i / 16)[1];
    } else {
      codes = reinterpret_cast<const uint32_t*>(w + i)[lane];
      lo = reinterpret_cast<const uint32_t*>(scales + i / 32)[0];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned group = __shfl(codes, (lane >> 2) + j * 8);
      float value;
      if constexpr (Nv) {
        const unsigned code = group >> ((lane & 3) * 4);
        const unsigned scale = ((j < 2 ? lo : hi) >> (16 * (j & 1) + 8 * (lane >> 4))) & 255;
        value = (DevE2M1(code) * DevE4M3(scale)) * outer;
      } else {
        const unsigned code = (group >> ((lane & 3) * 8)) & 255;
        value = DevE4M3(code) * DevE8M0((lo >> (8 * j)) & 255);
      }
#pragma unroll
      for (int r = 0; r < Rows; ++r) acc[r] += src[r * in + i + 32 * j + lane] * value;
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    const float sum = crucible::WaveSum(acc[r]);
    if (!lane) y[size_t(slot + r) * out + o] = sum;
  }
}

template <bool Nv>
__global__ void __launch_bounds__(256) InklingBlockFpTileKernel(
    DeviceBlockFp weights, const float* x, const int* ids, int top_k, int in, int out, bool down, float* y) {
  const int slot = blockIdx.y;
  BlockFpTile<Nv, 1>(weights, x, ids[slot], slot, down ? slot : slot / top_k, in, out, down, y);
}

template <bool Nv>
__global__ void __launch_bounds__(256) InklingGroupedBlockFpKernel(
    DeviceBlockFp weights, const float* x, const ExpertGroup* tasks, int in, int out, bool down, float* y) {
  const auto task = tasks[blockIdx.y];
  const int e = task.expert, r = task.first;
  switch (task.rows) {
    case 8: BlockFpTile<Nv, 8>(weights, x, e, r, r, in, out, down, y); break;
    case 4: BlockFpTile<Nv, 4>(weights, x, e, r, r, in, out, down, y); break;
    case 2: BlockFpTile<Nv, 2>(weights, x, e, r, r, in, out, down, y); break;
    case 1: BlockFpTile<Nv, 1>(weights, x, e, r, r, in, out, down, y); break;
  }
}

inline void LaunchGroupedBlockFp(DeviceBlockFp weights, const float* x, const ExpertGroup* tasks,
                                 int bound, int in, int out, bool down, float* y, hipStream_t stream) {
  const dim3 grid(out / 8, bound);
  if (weights.outer) {
    InklingGroupedBlockFpKernel<true><<<grid, 256, 0, stream>>>(weights, x, tasks, in, out, down, y);
  } else {
    InklingGroupedBlockFpKernel<false><<<grid, 256, 0, stream>>>(weights, x, tasks, in, out, down, y);
  }
  HIP_OK(hipGetLastError());
}

inline void LaunchBlockFp(DeviceBlockFp weights, const float* x, const int* ids, int slots,
                          int top_k, int in, int out, bool down, float* y, hipStream_t stream) {
  const dim3 grid((out + 7) / 8, slots);
  if (in % 128 == 0 && out % 8 == 0) {
    if (weights.outer) {
      InklingBlockFpTileKernel<true><<<grid, 256, 0, stream>>>(weights, x, ids, top_k, in, out, down, y);
    } else {
      InklingBlockFpTileKernel<false><<<grid, 256, 0, stream>>>(weights, x, ids, top_k, in, out, down, y);
    }
  } else if (weights.outer) {
    InklingBlockFpKernel<true><<<grid, 256, 0, stream>>>(weights, x, ids, top_k, in, out, down, y);
  } else {
    InklingBlockFpKernel<false><<<grid, 256, 0, stream>>>(weights, x, ids, top_k, in, out, down, y);
  }
  HIP_OK(hipGetLastError());
}

// A workgroup owns a whole Hadamard output block. The input transform runs
// directly in LDS. Each supported I is a multiple of 128, so span % PF == 0.
template <int Rows, int K = 2>
__device__ __forceinline__ void RoutedDot(int k, const crucible::LinJob& job,
                                         const crucible::GemvItem& item, uint32_t* xs) {
  constexpr int kLimit = (Rows > 4) ? kExl3Row8MaxK : crucible::kMaxWideDecodeK;
  // Non-temporal streaming weight loads (CACHE=4) are bitwise identical to CACHE=0
  // while keeping KV, blocks, suh/svh, and activations hot in the 32 MiB MALL.
  if (k == K) crucible::LinGemvBody<K, Rows, 4, false, true>(job, item, xs, true);
  else if constexpr (K < kLimit) RoutedDot<Rows, K + 1>(k, job, item, xs);
}

template <bool Grouped>
__global__ void __launch_bounds__(256) InklingRoutedExl3Kernel(
    const DeviceExl3Expert* __restrict__ experts, const int* __restrict__ ids,
    const float* __restrict__ x, float* y, int top_k, int in, int out, bool down,
    const ExpertGroup* tasks, int slots) {
  extern __shared__ uint32_t xs[];
  int slot = blockIdx.y, rows = 1, e;
  if constexpr (Grouped) {
    const auto task = tasks[blockIdx.y];
    rows = task.rows;
    if (!rows) return;
    slot = task.first;
    e = task.expert;
  } else {
    e = ids[slot];
  }
  const auto& expert = experts[e];
  const auto& lin = down ? expert.down : (blockIdx.z ? expert.up : expert.gate);
  const int blk = blockIdx.x;
  // LinGemvBody stores adjacent rows at stride O. Separate gate and up planes in grouped mode.
  const size_t row = Grouped ? size_t(blockIdx.z) * slots + slot : size_t(slot) * gridDim.z + blockIdx.z;
  float* dst = y + row * out;
  crucible::LinJob job{};
  job.tiles = lin.tiles;
  job.suh = lin.suh;
  job.svh = lin.svh;
  job.src = x + size_t(Grouped || down ? slot : slot / top_k) * in;
  job.partial = job.dst = dst;
  job.I = job.lds = in;
  job.O = job.ldd = out;
  job.R = rows;
  job.S = 1;
  job.epi = crucible::kEpiStore;
  const auto k = __builtin_amdgcn_readfirstlane(lin.k);
  const crucible::GemvItem item{0, 0, blk * 8, 8};
  if (Grouped && rows == 8) RoutedDot<8>(k, job, item, xs);
  else if (Grouped && rows == 7) RoutedDot<7>(k, job, item, xs);
  else if (Grouped && rows == 6) RoutedDot<6>(k, job, item, xs);
  else if (Grouped && rows == 5) RoutedDot<5>(k, job, item, xs);
  else if (Grouped && rows == 4) RoutedDot<4>(k, job, item, xs);
  else if (Grouped && rows == 3) RoutedDot<3>(k, job, item, xs);
  else if (Grouped && rows == 2) RoutedDot<2>(k, job, item, xs);
  else RoutedDot<1>(k, job, item, xs);
  __syncthreads();
  const int wave = threadIdx.x / 32;
  if (wave < rows) crucible::LinWriteBlock(job, wave, blk);
}

inline void LaunchRoutedExl3(const DeviceExl3Expert* experts, const int* ids, const float* x,
                             float* y, int slots, int top_k, int in, int out, bool down, hipStream_t stream,
                             const ExpertGroup* tasks = nullptr, int bound = 0, bool wide = false) {
  if (in % 128 || out % 128 || in > 32768) throw std::invalid_argument("inkling2: invalid routed EXL3 dimensions");
  const size_t bytes = size_t(in) * sizeof(__half);
  if (tasks) {
    const dim3 grid(out / 128, bound, down ? 1 : 2);
    InklingRoutedExl3Kernel<true><<<grid, 256, (wide ? 8 : 4) * bytes, stream>>>(
        experts, ids, x, y, top_k, in, out, down, tasks, slots);
  } else {
    const dim3 grid(out / 128, slots, down ? 1 : 2);
    InklingRoutedExl3Kernel<false><<<grid, 256, bytes, stream>>>(
        experts, ids, x, y, top_k, in, out, down, nullptr, slots);
  }
  HIP_OK(hipGetLastError());
}

}  // namespace crucible::inkling2
