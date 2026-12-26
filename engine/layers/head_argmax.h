#pragma once
#include "../gfx1151/common.h"
#include "../runtime/deepconf_device.h"
#include "../model/flashnext/geometry.h"

namespace crucible {
// The greedy head's ID for a row with a NaN or +Inf logit. sampling::RequireFiniteHeadIds turns it into an error.
inline constexpr int kNonfiniteId = -1;

// Writes kNonfiniteId for a row with a NaN or +Inf logit: `>` skips a NaN, so without the flag such
// a row gave its best finite token, or token 0, with no error. -Inf stays a masked logit, as in sampling.h.
// The flag does not change b or i0, so a finite row gives the same ID as before.
__global__ void __launch_bounds__(1024) ArgmaxKernel(const float* __restrict__ logits, int V,
                                                     int* __restrict__ out) {
  __shared__ float bv[32];
  __shared__ int bi[32];
  const int r = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const float* lg = logits + (size_t)r * V;
  float b = -INFINITY;
  int i0 = 0;
  bool bad = false;
  for (int i = threadIdx.x; i < V; i += 1024) {
    const float x = lg[i];
    bad |= !(x < INFINITY);  // NaN or +Inf
    if (x > b) {
      b = x;
      i0 = i;
    }
  }
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const float ov = __shfl_xor(b, m);
    const int oi = __shfl_xor(i0, m);
    if (ov > b || (ov == b && oi < i0)) {
      b = ov;
      i0 = oi;
    }
  }
  if (lane == 0) {
    bv[w] = b;
    bi[w] = i0;
  }
  const bool row_bad = __syncthreads_or(bad);
  if (threadIdx.x == 0) {
    b = bv[0];
    i0 = bi[0];
    for (int i = 1; i < 32; ++i)
      if (bv[i] > b || (bv[i] == b && bi[i] < i0)) {
        b = bv[i];
        i0 = bi[i];
      }
    out[r] = row_bad ? kNonfiniteId : i0;
  }
}

// The head projection has finished with its split partials. Use those bytes
// for the summary tiles instead of reserving a second vocabulary workspace.
inline void LaunchHeadArgmax(const float* logits, int rows, int* ids, float* partial,
                             DeepConfRow* confidence, hipStream_t stream = nullptr) {
  static_assert(kVocab <= deepconf::kMaxVocab);
  if (confidence) {
    deepconf::Launch(logits, kVocab, rows, reinterpret_cast<deepconf::TileSummary*>(partial), confidence, ids, stream);
  } else {
    ArgmaxKernel<<<rows, 1024, 0, stream>>>(logits, kVocab, ids);
  }
}

}  // namespace crucible
