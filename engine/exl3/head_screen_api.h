// Host launch ABI for plugins that link head_screen_tu without the model-specific EXL3 kernels.
#pragma once

#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "head_screen_policy.h"

namespace crucible {

struct HeadScreenStats;

void LaunchBuildHeadScreenQ2(int K, const uint32_t* tiles, const __half* svh, int I, int O, int front_s,
                             uint4* words_t, __half* scales_t, hipStream_t stream = nullptr, float* blk_mse = nullptr);
void LaunchHeadScreenConfidence(const float* src, const __half* suh, __half* xh, const uint4* words,
                                const __half* scales, int R, int O, float* maxima, HeadScreenStats stats,
                                hipStream_t stream);
void LaunchHeadScreenQ2Coarse(int I, const uint4* words_t, const __half* scales_t, const __half* xh,
                              int R, int O, float* maxima, hipStream_t stream = nullptr);
void LaunchHeadScreenSelectTopB(const float* maxima, int n_blocks, int top_b, int R, int* chosen,
                                hipStream_t stream = nullptr);
void LaunchHeadScreenSparseRescore(int K, int I, const uint32_t* tiles, const __half* svh, const __half* xh,
                                   const int* chosen, int top_b, int R, int O,
                                   float* partial, unsigned* done, float* rescored, hipStream_t stream = nullptr);
void LaunchHeadScreenArgmax(const float* rescored, const int* chosen, int top_b, int R, int O, int* out_ids,
                            hipStream_t stream = nullptr);
void LaunchHeadScreenLinIn(const float* src, const __half* suh, __half* xh, int I, int R,
                           hipStream_t stream = nullptr);

}  // namespace crucible
