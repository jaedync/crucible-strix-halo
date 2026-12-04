// Shared argument descriptor for PLE mix kernels (decode and prefill).
// Kept in a dedicated leaf header so modular TUs share one ABI definition.
#pragma once

#include "../model/flashnext/geometry.h"

namespace crucible {

struct PleArgs {
  const float* kv;                                      // [R][12800]: key 10240 | value 2560
  const float *norm_key1, *norm_query1, *norm_conv1;    // (1 + w), [10240]
  const float* conv;                                    // [10240][4]
  float* ring;                                          // [16][10240] normalized gated values, slot = pos & 15
  float* H;
  int pos0, R;
  int ldh = kWide;
};

}  // namespace crucible
