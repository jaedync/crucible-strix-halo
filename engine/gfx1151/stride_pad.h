// LPDDR5X bank-camping stride padding and MALL-resident MoE band planning helpers for gfx1151.
//
// Pure C++20 header (no HIP dependency) shared by engine host allocation code, prefill MoE planners,
// and host unit tests.
#pragma once

#include <cstddef>
#include <cstdint>

namespace crucible {

constexpr int kFp8MallMaxBands = 16;
constexpr int kFp8MallTargetRoutesPerBand = 4096;  // 4096 * 512 * 4 B = 8 MiB routed_mid inside 32 MiB MALL

// Strix Halo LPDDR5X bank-camping cliff: buffers < 4 MiB with power-of-2 row strides >= 4 KiB
// lose 52-66% effective bandwidth. Padding by +256 B (+64 floats) eliminates bank camping.
constexpr bool IsLpddr5xBankCliffStride(size_t row_bytes) noexcept {
  return row_bytes >= 4096u && (row_bytes & (row_bytes - 1u)) == 0u;
}

constexpr int PadLpddr5xFloatStride(int row_elems, int pad_elems = 64) noexcept {
  if (row_elems <= 0) return row_elems;
  return IsLpddr5xBankCliffStride(static_cast<size_t>(row_elems) * sizeof(float)) ? (row_elems + pad_elems)
                                                                                  : row_elems;
}

// Each 5 KiB FP16 PLE input row starts 5 KiB after the previous row.
// Add two cache lines (256 B, 128 halfs) only for the measured bulk projection, never for packed tiles.
constexpr int kPlePadMinRows = 512;
constexpr size_t kPlePadRowBytes = 5u * 1024u;
constexpr int kPlePadElems = 128;
constexpr int PrefillPleHalfStride(int hidden, int rows) noexcept {
  return hidden > 0 && static_cast<size_t>(hidden) * sizeof(uint16_t) == kPlePadRowBytes &&
         rows >= kPlePadMinRows
      ? hidden + kPlePadElems
      : hidden;
}

// Selects vertical expert-band count so each band's routed_mid stays <= ~8 MiB inside 32 MiB MALL.
// Small prefills (total_routes <= kFp8MallTargetRoutesPerBand) stay at 1 band (zero extra launches).
constexpr int ChooseFp8MoeMallBands(int total_routes, int num_experts) noexcept {
  if (total_routes <= kFp8MallTargetRoutesPerBand || num_experts <= 1) return 1;
  int bands = (total_routes + kFp8MallTargetRoutesPerBand - 1) / kFp8MallTargetRoutesPerBand;
  if (bands > kFp8MallMaxBands) bands = kFp8MallMaxBands;
  if (bands > num_experts) bands = num_experts;
  return bands;
}

// Deterministic contiguous partition of [0, num_experts) into total_bands bands.
constexpr void Fp8MoeMallBandRange(int band, int total_bands, int num_experts, int& e_begin, int& e_end) noexcept {
  if (total_bands <= 1 || band <= 0) e_begin = 0;
  else e_begin = (band * num_experts) / total_bands;
  if (total_bands <= 1 || band + 1 >= total_bands) e_end = num_experts;
  else e_end = ((band + 1) * num_experts) / total_bands;
}

// Pure-host dispatch decision for LaunchBf16LinearView (shared with unit tests).
enum class Bf16LinearViewAction { kRawLinear, kUnpackThenWmma, kHuffmanGemv };

constexpr Bf16LinearViewAction SelectBf16LinearViewAction(bool has_raw_w, bool has_huff, bool want_wmma, int O, int I,
                                                          bool has_unpack_scratch, size_t unpack_cap_elems) noexcept {
  if (!has_huff) return Bf16LinearViewAction::kRawLinear;
  if (want_wmma) {
    if (has_raw_w) return Bf16LinearViewAction::kRawLinear;
    if (has_unpack_scratch && O > 0 && I > 0 &&
        static_cast<size_t>(O) * static_cast<size_t>(I) <= unpack_cap_elems) {
      return Bf16LinearViewAction::kUnpackThenWmma;
    }
  }
  return Bf16LinearViewAction::kHuffmanGemv;
}

// PrefillMoeHalf router input source: when HcRead runs bulk prefill with half_only=true,
// HcRead writes xh_ (FP16) and leaves x_ (FP32) untouched.
constexpr bool PrefillRouterUsesXh(bool half_only, bool hc_uses_bulk_prefill) noexcept {
  return half_only && hc_uses_bulk_prefill;
}

}  // namespace crucible
