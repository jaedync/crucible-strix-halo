// Device half of startup lm_head-only PEFT LoRA adapter (lm_head_lora.h has the host loader and CPU reference).
// Computes logits[t, v] += scale * (B @ (A @ x[t]))[v] in FP32 accumulation with 0 VGPR scratch spills and
// row-count-exact reduction order across R = 1..kPackedRows.
#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

#include "lm_head_lora.h"
#if !defined(MODULAR_BUILD) || defined(MODULAR_LAYERS_TU)
#include "../gfx1151/common.h"
#endif

namespace crucible {

struct LmHeadLoraDev {
  const float* a = nullptr;           // [rank, hidden] FP32
  const uint16_t* b_bf16_t = nullptr; // [rank, vocab] BF16 transposed (mutually exclusive with b_f32_t)
  const float* b_f32_t = nullptr;     // [rank, vocab] FP32 transposed
  int hidden = 0;
  int vocab = 0;
  int rank = 0;
  float scale = 0.f;

  bool Valid() const {
    return a != nullptr && (b_bf16_t != nullptr || b_f32_t != nullptr) && hidden > 0 && vocab > 0 && rank > 0;
  }
};

#if defined(MODULAR_BUILD) && !defined(MODULAR_LAYERS_TU)
void LaunchLmHeadLoraAdd(const LmHeadLoraDev& lora, const float* x, int x_ld,
                         float* logits, int logits_ld, float* mid, int R, hipStream_t stream = 0);
#else

// Step 1: mid[t, k] = scale * dot(x[t], A[k]) in fixed-order wave32/block reduction.
// Launch: grid(rank, R), block(256).
__global__ void __launch_bounds__(256) LmHeadLoraProjAKernel(
    const float* __restrict__ x, int x_ld, const float* __restrict__ a,
    float* __restrict__ mid, float scale, int in_dim, int rank) {
  const int k = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(x_ld);
  const float* ar = a + static_cast<size_t>(k) * static_cast<size_t>(in_dim);
  float sum = 0.f;
  for (int d = tid; d < in_dim; d += 256) sum = __fmaf_rn(xr[d], ar[d], sum);
  __shared__ float red[8];
  const float tot = BlockSum<256>(sum, red);
  if (tid == 0) mid[static_cast<size_t>(t) * static_cast<size_t>(rank) + static_cast<size_t>(k)] = tot * scale;
}

// Step 2: logits[t, v] += sum_{k=0..rank-1} mid[t, k] * B_T[k, v] (4 rows per block, 100% coalesced B_T loads).
// Launch: grid((vocab + 255) / 256, (R + 3) / 4), block(256).
template <bool kBf16>
__global__ void __launch_bounds__(256) LmHeadLoraProjBAddKernel(
    const float* __restrict__ mid, const void* __restrict__ b_t,
    float* __restrict__ logits, int logits_ld, int R, int vocab, int rank) {
  const int v = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  if (v >= vocab) return;
  const int rows = (R - t0 < 4) ? (R - t0) : 4;
  const uint16_t* b16 = kBf16 ? static_cast<const uint16_t*>(b_t) : nullptr;
  const float* b32 = kBf16 ? nullptr : static_cast<const float*>(b_t);
  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  for (int k = 0; k < rank; ++k) {
    float bv;
    if constexpr (kBf16) {
      bv = Bf16(b16[static_cast<size_t>(k) * static_cast<size_t>(vocab) + static_cast<size_t>(v)]);
    } else {
      bv = b32[static_cast<size_t>(k) * static_cast<size_t>(vocab) + static_cast<size_t>(v)];
    }
    acc0 = __fmaf_rn(mid[static_cast<size_t>(t0) * static_cast<size_t>(rank) + static_cast<size_t>(k)], bv, acc0);
    if (rows > 1)
      acc1 = __fmaf_rn(mid[static_cast<size_t>(t0 + 1) * static_cast<size_t>(rank) + static_cast<size_t>(k)], bv, acc1);
    if (rows > 2)
      acc2 = __fmaf_rn(mid[static_cast<size_t>(t0 + 2) * static_cast<size_t>(rank) + static_cast<size_t>(k)], bv, acc2);
    if (rows > 3)
      acc3 = __fmaf_rn(mid[static_cast<size_t>(t0 + 3) * static_cast<size_t>(rank) + static_cast<size_t>(k)], bv, acc3);
  }
  logits[static_cast<size_t>(t0) * static_cast<size_t>(logits_ld) + static_cast<size_t>(v)] += acc0;
  if (rows > 1)
    logits[static_cast<size_t>(t0 + 1) * static_cast<size_t>(logits_ld) + static_cast<size_t>(v)] += acc1;
  if (rows > 2)
    logits[static_cast<size_t>(t0 + 2) * static_cast<size_t>(logits_ld) + static_cast<size_t>(v)] += acc2;
  if (rows > 3)
    logits[static_cast<size_t>(t0 + 3) * static_cast<size_t>(logits_ld) + static_cast<size_t>(v)] += acc3;
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchLmHeadLoraAdd(const LmHeadLoraDev& lora, const float* x, int x_ld,
                         float* logits, int logits_ld, float* mid, int R, hipStream_t stream = 0) {
  if (!lora.Valid() || R <= 0) return;
  LmHeadLoraProjAKernel<<<dim3(static_cast<unsigned>(lora.rank), static_cast<unsigned>(R)), 256, 0, stream>>>(
      x, x_ld, lora.a, mid, lora.scale, lora.hidden, lora.rank);
  const dim3 grid_b(static_cast<unsigned>((lora.vocab + 255) / 256), static_cast<unsigned>((R + 3) / 4));
  if (lora.b_bf16_t != nullptr) {
    LmHeadLoraProjBAddKernel<true><<<grid_b, 256, 0, stream>>>(
        mid, lora.b_bf16_t, logits, logits_ld, R, lora.vocab, lora.rank);
  } else {
    LmHeadLoraProjBAddKernel<false><<<grid_b, 256, 0, stream>>>(
        mid, lora.b_f32_t, logits, logits_ld, R, lora.vocab, lora.rank);
  }
}

#endif

}  // namespace crucible
