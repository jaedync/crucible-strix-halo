// Pure-host BF16 linear dispatch rule shared by engine/layers/qwen4_kernels.h and engine/runtime/verify_dispatch.h.
// Keeps decode and packed verify passes (R = 1..kPackedRows) on bit-exact <=16-row GEMV kernels instead of WMMA,
// while bulk prefill (bulk_prefill = true, R > kMaxRows) uses WMMA so solo and PrefillBatch share reduction order.
#pragma once

#include "../model/flashnext/geometry.h"

namespace crucible {

enum class Bf16LinearPath { kGemvExact, kGemvChunked16, kWmma64, kWmma128 };

constexpr Bf16LinearPath SelectBf16LinearPath(int R, int I, bool residual, bool exact_decode,
                                              bool bulk_prefill = false) {
  if (R <= 0) return Bf16LinearPath::kGemvExact;
  if (!exact_decode && !residual && R >= 64 && I > 0 && (I % 32) == 0) return Bf16LinearPath::kWmma128;
  if (!exact_decode && (R > kPackedRows || (bulk_prefill && R > kMaxRows))) return Bf16LinearPath::kWmma64;
  if (R > 16) return Bf16LinearPath::kGemvChunked16;
  return Bf16LinearPath::kGemvExact;
}

}  // namespace crucible
