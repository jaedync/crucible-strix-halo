// Dense FP16 prefill projection (the two Engram input projections).
// The four waves of a workgroup share each input and weight tile through LDS. A wave that loads its own copy waits for
// the L2 cache for more than half of its time.
#pragma once

#include "../../exl3/prefill_half.h"
#include "prefill_wmma.h"

namespace crucible::deepseekv41 {

// x is the packed input of Dsv41PackDenseKernel<false>, weights are [cols, width]. Each workgroup computes 128 rows by
// 128 columns. Every output adds its tiles in ascending order. Grid: (ceil(rows / 128), cols / 128), Block: 128.
__global__ void __launch_bounds__(128) Dsv41F16ProjectKernel(
    const __half* __restrict__ x, const __half* __restrict__ weights, int rows, int width, int cols,
    bool round, float* __restrict__ dst) {
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert(kDsv41DenseRows == 128);
  using U4 = uint32_t __attribute__((ext_vector_type(4)));
  // Two stages. A stage holds one input tile and one weight tile for 128 rows and 128 columns.
  alignas(16) __shared__ char lds[2 * kHalfKBlock];
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int first = static_cast<int>(blockIdx.x) * 128, col0 = static_cast<int>(blockIdx.y) * 128;
  const int steps = width >> 4;
  const uint32_t x_bytes = static_cast<uint32_t>(rows) * static_cast<uint32_t>(width) * 2u;
  const uint32_t w_stride = static_cast<uint32_t>(width) * 2u;
  const auto xs = StreamRsrc(reinterpret_cast<const uint32_t*>(x), x_bytes);
  const auto ws = StreamRsrc(reinterpret_cast<const uint32_t*>(weights), static_cast<uint32_t>(cols) * w_stride);
  uint32_t x_at[2], w_at[2], lds_at[2];
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int half = (tid + q * 128) & 1, line = (tid + q * 128) >> 1;
    x_at[q] = first + line < rows ? static_cast<uint32_t>(first + line) * 32u + half * 16u : x_bytes;
    w_at[q] = static_cast<uint32_t>(col0 + line) * w_stride + half * 16u;
    lds_at[q] = static_cast<uint32_t>(half * kHalfPlane + line * 16);
  }
  U4 next[2][4];
  // After the last tile the offset stays at the end of the input, where the buffer bounds return zero.
  auto fetch = [&](int tile, auto slot) {
    const int k = min(tile, steps);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      next[slot][q] = __builtin_amdgcn_raw_buffer_load_b128(xs, x_at[q], k * rows * 32, 0);
      next[slot][2 + q] = __builtin_amdgcn_raw_buffer_load_b128(ws, w_at[q], k * 32, 0);
    }
  };
  auto put = [&](int k, auto slot) {
    char* stage = lds + (k & 1) * kHalfKBlock;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      *reinterpret_cast<U4*>(stage + lds_at[q]) = next[slot][q];
      *reinterpret_cast<U4*>(stage + 2 * kHalfPlane + lds_at[q]) = next[slot][2 + q];
    }
  };
  auto fragment = [&](const char* plane, int line) {
    GemmH16 f;
    auto* p = reinterpret_cast<U4*>(&f);
    p[0] = *reinterpret_cast<const U4*>(plane + line * 16);
    p[1] = *reinterpret_cast<const U4*>(plane + kHalfPlane + line * 16);
    return f;
  };
  const int row_line = (wave >> 1) * 64 + (lane & 15), col_line = (wave & 1) * 64 + (lane & 15);
  GemmF8 acc[4][4] = {};
  using Slot0 = std::integral_constant<int, 0>;
  using Slot1 = std::integral_constant<int, 1>;
  fetch(0, Slot0{});
  put(0, Slot0{});
  fetch(1, Slot1{});
  GemmGroupSync();
  auto step = [&](int k, auto slot) {
    using Other = std::integral_constant<int, 1 - decltype(slot)::value>;
    fetch(k + 2, slot);
    const char* stage = lds + (k & 1) * kHalfKBlock;
    GemmH16 a[4], b[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) a[r] = fragment(stage, row_line + r * 16);
#pragma unroll
    for (int c = 0; c < 4; ++c) b[c] = fragment(stage + 2 * kHalfPlane, col_line + c * 16);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (c == 2) {
        __builtin_amdgcn_sched_barrier(0);
        put(k + 1, Other{});
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[c][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[r], b[c], acc[c][r]);
    }
    asm volatile("" ::: "memory");
    GemmGroupSync();
  };
  for (int k = 0; k < steps; k += 2) {
    step(k, Slot0{});
    if (k + 1 < steps) step(k + 1, Slot1{});
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = first + (wave >> 1) * 64 + 16 * r + 2 * z + (lane >> 4);
      if (row >= rows) continue;
      float* p = dst + static_cast<size_t>(row) * static_cast<size_t>(cols) + col0 + col_line;
#pragma unroll
      for (int c = 0; c < 4; ++c) p[16 * c] = round ? Dsv41RoundBf16(acc[c][r][z]) : acc[c][r][z];
    }
  }
#endif
}

}  // namespace crucible::deepseekv41
