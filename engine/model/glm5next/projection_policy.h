// Host dispatch for GLM dense FP16 projections.
#pragma once

#include "../../layers/numerics.h"

namespace crucible::glm5next {

inline constexpr bool Glm5NextLinearF16Wmma(int rows, int in_dim, bool exact_decode) {
  return !exact_decode && rows >= 32 && (in_dim & 15) == 0;
}

// Both separate and fused indexer WMMA kernels round activations to FP16. Exact mode keeps them in FP32.
inline bool Glm5NextIndexerWmma(int rows, int in_dim, bool exact_decode) {
  return Glm5NextLinearF16Wmma(rows, in_dim, exact_decode) && !crucible::NumericsExact();
}

}  // namespace crucible::glm5next
