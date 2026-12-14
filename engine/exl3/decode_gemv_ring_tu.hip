// Standalone decode EXL3 ring kernel translation unit (LinRingFlowKernel, LinRingRowsKernel) for modular
// CMake + Ninja builds (zero -fgpu-rdc). Exports LaunchLinRingFlowModular, LaunchLinRingRowsModular, and
// DecodeRingLookaheadInit (TU-local g_lookahead).
#define MODULAR_BUILD 1
#define MODULAR_DECODE_RING_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "exl3_ring.h"
#include "ring_rows.h"

namespace crucible {
namespace {
__global__ void DecodeRingLookaheadInitKernel(LookaheadState* s) { g_lookahead = s; }
}  // namespace

void DecodeRingLookaheadInit(LookaheadState* s) { DecodeRingLookaheadInitKernel<<<1, 1>>>(s); }

void LaunchLinRingFlowModular(bool wide, bool front, int grid, size_t lds2, const LinJob* jobs, const GemvItem* items,
                              int nitems, int words, bool in, bool out) {
  if (wide) {
    if (front) LinRingFlowKernel<true, kMaxWideDecodeK><<<grid, 320, lds2>>>(jobs, items, nitems, words, in, out);
    else LinRingFlowKernel<false, kMaxWideDecodeK><<<grid, 320, lds2>>>(jobs, items, nitems, words, in, out);
  } else if (front) {
    LinRingFlowKernel<true><<<grid, 320, lds2>>>(jobs, items, nitems, words, in, out);
  } else {
    LinRingFlowKernel<false><<<grid, 320, lds2>>>(jobs, items, nitems, words, in, out);
  }
}

#ifdef QWEN4_MODEL_TARGET
void LaunchLinRingRowsModular(int R, bool wide, bool front, int grid, const LinJob* jobs, const GemvItem* items,
                              int nitems, bool out, hipStream_t stream) {
  // Chunk R > 16 into <=16-row bit-exact passes (0 VGPR spill, 0 new template instantiations for 17..32).
  auto launch_chunk = [&]<bool F>(int n, int row_off) {
    if (wide) {
      if constexpr (F) {
        switch (n) {
          case 1: LinRingRowsWideKernel<1, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 2: LinRingRowsWideKernel<2, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 3: LinRingRowsWideKernel<3, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 4: LinRingRowsWideKernel<4, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 5: LinRingRowsWideKernel<5, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 6: LinRingRowsWideKernel<6, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 7: LinRingRowsWideKernel<7, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 8: LinRingRowsWideKernel<8, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 9: LinRingRowsWideKernel<9, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 10: LinRingRowsWideKernel<10, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 11: LinRingRowsWideKernel<11, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 12: LinRingRowsWideKernel<12, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 13: LinRingRowsWideKernel<13, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 14: LinRingRowsWideKernel<14, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 15: LinRingRowsWideKernel<15, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          default: LinRingRowsWideKernel<16, true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        }
      } else {
        switch (n) {
          case 1: LinRingRowsWideKernel<1, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 2: LinRingRowsWideKernel<2, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 3: LinRingRowsWideKernel<3, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 4: LinRingRowsWideKernel<4, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 5: LinRingRowsWideKernel<5, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 6: LinRingRowsWideKernel<6, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 7: LinRingRowsWideKernel<7, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 8: LinRingRowsWideKernel<8, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 9: LinRingRowsWideKernel<9, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 10: LinRingRowsWideKernel<10, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 11: LinRingRowsWideKernel<11, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 12: LinRingRowsWideKernel<12, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 13: LinRingRowsWideKernel<13, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 14: LinRingRowsWideKernel<14, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          case 15: LinRingRowsWideKernel<15, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
          default: LinRingRowsWideKernel<16, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        }
      }
      return;
    }
    if constexpr (F) {
      switch (n) {
        case 1: LinRingRowsKernel<1><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 2: LinRingRowsKernel<2><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 3: LinRingRowsKernel<3><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 4: LinRingRowsKernel<4><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 5: LinRingRowsKernel<5><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 6: LinRingRowsKernel<6><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 7: LinRingRowsKernel<7><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 8: LinRingRowsKernel<8><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 9: LinRingRowsKernel<9><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 10: LinRingRowsKernel<10><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 11: LinRingRowsKernel<11><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 12: LinRingRowsKernel<12><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 13: LinRingRowsKernel<13><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 14: LinRingRowsKernel<14><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 15: LinRingRowsKernel<15><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        default: LinRingRowsKernel<16><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      }
    } else {
      switch (n) {
        case 1: LinRingRowsKernel<1, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 2: LinRingRowsKernel<2, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 3: LinRingRowsKernel<3, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 4: LinRingRowsKernel<4, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 5: LinRingRowsKernel<5, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 6: LinRingRowsKernel<6, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 7: LinRingRowsKernel<7, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 8: LinRingRowsKernel<8, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 9: LinRingRowsKernel<9, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 10: LinRingRowsKernel<10, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 11: LinRingRowsKernel<11, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 12: LinRingRowsKernel<12, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 13: LinRingRowsKernel<13, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 14: LinRingRowsKernel<14, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 15: LinRingRowsKernel<15, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        default: LinRingRowsKernel<16, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      }
    }
  };
  if (!wide && front && R > ring_rows::kRingChunkRows && R <= ring_rows::kRingRowsMax) {
    LinRingRowsDyn32Kernel<true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, R);
    return;
  }
  for (int row_off = 0; row_off < R; row_off += ring_rows::kRingChunkRows) {
    const int n = (R - row_off < ring_rows::kRingChunkRows) ? (R - row_off) : ring_rows::kRingChunkRows;
    if (front) launch_chunk.template operator()<true>(n, row_off);
    else launch_chunk.template operator()<false>(n, row_off);
  }
}
#else
void LaunchLinRingRowsModular(int R, bool front, int grid, const LinJob* jobs, const GemvItem* items, int nitems,
                              bool out, hipStream_t stream) {
  if (front && R > ring_rows::kRingChunkRows && R <= ring_rows::kRingRowsMax) {
    LinRingRowsDyn32Kernel<true><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, R);
    return;
  }
  for (int row_off = 0; row_off < R; row_off += ring_rows::kRingChunkRows) {
    const int n = (R - row_off < ring_rows::kRingChunkRows) ? (R - row_off) : ring_rows::kRingChunkRows;
    if (front) {
      switch (n) {
        case 1: LinRingRowsKernel<1><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 2: LinRingRowsKernel<2><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 3: LinRingRowsKernel<3><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 4: LinRingRowsKernel<4><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 5: LinRingRowsKernel<5><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 6: LinRingRowsKernel<6><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 7: LinRingRowsKernel<7><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 8: LinRingRowsKernel<8><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 9: LinRingRowsKernel<9><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 10: LinRingRowsKernel<10><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 11: LinRingRowsKernel<11><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 12: LinRingRowsKernel<12><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 13: LinRingRowsKernel<13><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 14: LinRingRowsKernel<14><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        case 15: LinRingRowsKernel<15><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
        default: LinRingRowsKernel<16><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      }
      continue;
    }
    switch (n) {
      case 1: LinRingRowsKernel<1, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 2: LinRingRowsKernel<2, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 3: LinRingRowsKernel<3, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 4: LinRingRowsKernel<4, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 5: LinRingRowsKernel<5, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 6: LinRingRowsKernel<6, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 7: LinRingRowsKernel<7, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 8: LinRingRowsKernel<8, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 9: LinRingRowsKernel<9, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 10: LinRingRowsKernel<10, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 11: LinRingRowsKernel<11, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 12: LinRingRowsKernel<12, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 13: LinRingRowsKernel<13, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 14: LinRingRowsKernel<14, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      case 15: LinRingRowsKernel<15, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
      default: LinRingRowsKernel<16, false><<<grid, 320, 0, stream>>>(jobs, items, nitems, out, row_off); break;
    }
  }
}
#endif
}  // namespace crucible
