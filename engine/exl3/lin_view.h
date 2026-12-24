// Device pointer view of one loaded linear weight: EXL3 tiles with their scale vectors, raw BF16 or Huffman BF16.
// The loader (model/flashnext/model.h) fills it; the view owns no memory.
#pragma once

#include "../gfx1151/common.h"
#include "../gfx1151/huffman_bf16_codec.h"

namespace crucible {

struct Lin {
  int I = 0, O = 0, K = 0;
  uint32_t* tiles = nullptr;
  __half* suh = nullptr;
  __half* svh = nullptr;
  int front_s = 0;  // > 0: tiles in front order (front_order.h) for this decode split
  uint16_t* bf16 = nullptr;  // non-null: raw BF16 [O][I] row-major weight (no Hadamard/EXL3)
  huff_bf16::Bf16HuffmanDeviceView huff;  // valid: 0-ULP Wave32 BF16 Huffman-in-LDS weight
  bool IsBf16() const { return bf16 != nullptr || huff.Valid(); }
};

}  // namespace crucible
