// Rotate the stream to spread simultaneous wave reads across memory channels.
#pragma once

#if defined(__HIPCC__) || defined(__HIP__)
#define CRUCIBLE_STAGGER_HD __host__ __device__ __forceinline__
#else
#define CRUCIBLE_STAGGER_HD
#endif

namespace crucible {

// Use physical coordinates, not the order of active rows. Changing the starting
// chunk changes FP32 accumulation order. Both layouts require a positive count.
CRUCIBLE_STAGGER_HD constexpr int DenseChannelOffset(int count, int wave, int task, int plane = 0) {
  return (wave * 5 + task * 3 + plane * 7) % count;
}

// Keep the wave term at the call site. Folding it into the helper adds a
// scalar delay in the gfx1151 MoE loop with ROCm 10.2.
constexpr int kGroupedWaveStride = 3;
CRUCIBLE_STAGGER_HD constexpr int GroupedChannelPhase(int group, int plane, int stream) {
  return group * 5 + plane * 7 + stream * 3;
}

struct ChannelStagger {
  int count, offset;

  // Both index and offset are in [0, count). One subtraction avoids division in the tile loop.
  CRUCIBLE_STAGGER_HD constexpr int operator()(int index) const {
    const int pos = index + offset;
    return pos >= count ? pos - count : pos;
  }
};

}  // namespace crucible

#undef CRUCIBLE_STAGGER_HD
