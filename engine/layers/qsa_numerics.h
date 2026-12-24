// The QSA storage formats that the environment selects (Flash-Next and Qwen4). Apart from numerics.h, which every model
// family includes, because the resolvers need the QSA geometry (cache_storage.h).
#pragma once

#include "../gfx1151/limits.h"
#include "cache_storage.h"
#include "numerics.h"

namespace crucible {
// Runtime CRUCIBLE_QSA_POOL_BF16 resolution: "auto"/unset enables BF16 on EXL3 checkpoints and keeps FP32
// on FP8 checkpoints; "0" forces FP32; "1" forces BF16; CRUCIBLE_EXACT=1 forces FP32 unconditionally
// while still rejecting invalid values.
inline bool QsaPoolBf16FromEnv(bool native_fp8_bf16) {
  return ResolveQsaPoolBf16(QsaPoolBf16Text(), NumericsExact(), native_fp8_bf16);
}

// Runtime CRUCIBLE_QSA_KV_QUANT resolution: "fp16"/unset keeps FP16 K/V (kvl = 0), "q8" enables inline Q8_0-g32
// K/V (kvl = 1, 272 B/head), "q8-q4_1" enables hybrid Q8_0-g32 K + affine Q4_1-g32 V (kvl = 5, 272/160 B/head);
// CRUCIBLE_EXACT=1 forces fp16 (0) unconditionally while still rejecting invalid values.
inline int QsaKvLayoutFromEnv() {
  return ResolveQsaKvQuant(QsaKvQuantText(), NumericsExact());
}
}  // namespace crucible
