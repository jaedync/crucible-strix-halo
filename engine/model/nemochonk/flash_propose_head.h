// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>
#include <cmath>

namespace crucible::nemochonk::flash::propose_head {

struct Top2Result {
  int top;
  float lead;
};

// Compute exact top-1 index and (top1 - top2) lead directly on GPU to avoid D2H
// transfer of 65,536 proposal logits per active slot on every draft step.
static __global__ void __launch_bounds__(256) ExactTop2Kernel(
    const float* __restrict__ scores, int vocab, Top2Result* __restrict__ out) {
  const int r = int(blockIdx.x), t = int(threadIdx.x), lane = t & 31, wave = t >> 5;
  const float* p = scores + size_t(r) * vocab;
  float v1 = -INFINITY, v2 = -INFINITY;
  int i1 = 0;
  for (int tok = t; tok < vocab; tok += 256) {
    const float v = p[tok];
    if (v > v1 || (v == v1 && tok < i1)) { v2 = v1; v1 = v; i1 = tok; }
    else if (v > v2) { v2 = v; }
  }
  __shared__ float sv1[8], sv2[8];
  __shared__ int si1[8];
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    const float ov1 = __shfl_xor(v1, d, 32), ov2 = __shfl_xor(v2, d, 32);
    const int oi1 = __shfl_xor(i1, d, 32);
    if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v2 = fmaxf(v1, ov2); v1 = ov1; i1 = oi1; }
    else if (ov1 > v2) { v2 = ov1; }
  }
  if (!lane) { sv1[wave] = v1; sv2[wave] = v2; si1[wave] = i1; }
  __syncthreads();
  if (!t) {
    float fv1 = sv1[0], fv2 = sv2[0];
    int fi1 = si1[0];
    for (int w = 1; w < 8; ++w) {
      if (sv1[w] > fv1 || (sv1[w] == fv1 && si1[w] < fi1)) {
        fv2 = fmaxf(fv1, sv2[w]); fv1 = sv1[w]; fi1 = si1[w];
      } else if (sv1[w] > fv2) {
        fv2 = sv1[w];
      }
    }
    out[r] = {fi1, fv1 - fv2};
  }
}

struct State {
  Top2Result* top2_dev = nullptr;
};

}  // namespace crucible::nemochonk::flash::propose_head
