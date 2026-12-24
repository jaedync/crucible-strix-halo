// Device pointer views of loaded weights that the layer operators read: one linear (exl3/lin_view.h) and one
// hyper-connection site. The loader (model/flashnext/model.h) fills them; the views own no memory.
#pragma once

#include "../exl3/lin_view.h"
#include "../gfx1151/common.h"
#include "../gfx1151/huffman_bf16_codec.h"
#include "hc_int8.h"

namespace crucible {

struct Hc {
  __half* fn = nullptr;  // [M][10240] = [down; inject] * (1 + w)
  int M = 0;
  float* w1 = nullptr;   // (1 + w) [10240]
  __half* up = nullptr;  // [10240][320]
  // Fragment-order copies for bulk prefill, or null.
  __half* fnf = nullptr;
  __half* upf = nullptr;
  // CRUCIBLE_HC_WMMA=2: int8 fn and up for the WMMA decode read; fn and up then hold W' (hc_int8.h).
  HcW8 q8;
  // 0-ULP exact Wave32 BF16 Huffman-in-LDS copies for non-INT8 (CRUCIBLE_EXACT=1 / FP16) HC sites.
  huff_bf16::Bf16HuffmanDeviceView fn_huff;  // [M * kStreams, kHidden]
  huff_bf16::Bf16HuffmanDeviceView up_huff;  // [kWide, kRank] (superblocked)
};

}  // namespace crucible
