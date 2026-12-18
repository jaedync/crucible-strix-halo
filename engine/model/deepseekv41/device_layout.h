// Device-copyable DeepSeek-V4.1 weight descriptors shared by the resident loader and the
// runtime expert store. Kept free of HIP-only types beyond __half so both can include it.
#pragma once

#include <hip/hip_fp16.h>

#include <cstdint>

namespace crucible::deepseekv41 {

// Device-copyable linear weight descriptor supporting EXL3 mul1 (K=1, 15, 2, 25, 3, 35, 4..8),
// native dense F16 (exl3_k == -1), dense FP32 (exl3_k == 0), and block FP8 (exl3_k == -2).
struct Dsv41DeviceLinear {
  int striped = 0;  // Four 32-bit fields fit before the first pointer.
  int in_dim = 0;
  int out_dim = 0;
  int exl3_k = 0;  // 0: F32, -1: F16, -2: block FP8, positive: EXL3
  // FP8 and EXL3 are mutually exclusive. Keep the descriptor and expert tables the same size.
  union { const uint32_t* tiles = nullptr; const uint8_t* weight_fp8; };
  union { const __half* in_scale = nullptr; const uint8_t* block_scale; };
  const __half* out_scale = nullptr;
  const float* weight_f32 = nullptr;
  const __half* weight_f16 = nullptr;

  __host__ __device__ bool IsBlockFp8() const noexcept { return exl3_k == -2; }
  __host__ __device__ bool IsExl3() const noexcept { return exl3_k > 0; }
  __host__ __device__ bool IsDenseF16() const noexcept { return exl3_k == -1 && weight_f16 != nullptr; }
};

static_assert(sizeof(Dsv41DeviceLinear) == 56);

struct Dsv41DeviceExpert {
  Dsv41DeviceLinear w1;
  Dsv41DeviceLinear w2;
  Dsv41DeviceLinear w3;
};

}  // namespace crucible::deepseekv41
