// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "rabitq_gpu.h"
#include "dense_rows.h"

namespace crucible::rabitq {
// The EXL3 output transform couples 128 IDs. Evaluate a touched block
// once, with the original front S=1 matvec and original epilogue.
template<int Bits>
static __global__ void __launch_bounds__(256) RescoreExl3(View v, Exl3Head h, const __half* x, bool seeds) {
  const int i = blockIdx.x;
  const int g = seeds ? v.x->seeds[i] / 128 : i;
  if (seeds) {
    if (i && v.x->seeds[i-1] / 128 == g) return;
  } else if (!v.flags[g] && !v.audit) return;
  __shared__ uint32_t xs[kHeadScreenDimFlashNext / 2];
  LinJob job{};
  job.tiles = h.tiles;
  job.svh = h.sv;
  job.xh = const_cast<__half*>(x);
  job.partial = job.dst = v.exact;
  job.I = h.dim;
  job.O = job.ldd = h.rows;
  job.R = job.S = 1;
  job.epi = kEpiStore;
  LinGemvBody<Bits, 1, 4, true, true>(job, {0, 0, g * 8, 8}, xs);
  if (threadIdx.x < 32) LinWriteBlock(job, 0, g);
}

template<class F> inline void Dispatch(int bits, F fn) {
  switch (bits) {
    case 5: return fn.template operator()<5>();
    case 6: return fn.template operator()<6>();
    case 7: return fn.template operator()<7>();
    case 8: return fn.template operator()<8>();
    default: throw std::invalid_argument("unsupported RaBitQ EXL3 width");
  }
}

#ifndef MODULAR_BUILD
inline
#endif
void BuildExl3(Index& index, Exl3Head h, const char* path) {
  if ((h.dim != kHeadScreenDimQwen4 && h.dim != kHeadScreenDimFlashNext) || h.rows < kSeeds * 128 || h.rows % 256)
    throw std::invalid_argument("unsupported RaBitQ EXL3 shape");
  index.Init(h.dim, h.rows, path, h.Key(), /*exl3=*/true);
  const View v = index.view;
  constexpr int tile = 4096;
  auto rows = Allocate(tile * h.dim * sizeof(float));
  auto sub = Allocate(tile * v.rank * sizeof(float));
  Check(hipMemsetAsync(v.packet, 0, offsetof(Packet, items)));
  Dispatch(h.bits, [&]<int Bits>() {
    for (int first = 0; first < v.rows; first += tile) {
      const int n = std::min(tile, v.rows - first);
      Exl3DenseRowsKernel<Bits><<<dim3(h.dim / 16, n / 128), 256>>>(
          h.tiles, h.sv, nullptr, h.dim, h.rows, 1, static_cast<float*>(rows.get()), first / 128);
      Encode(v, static_cast<float*>(rows.get()), static_cast<float*>(sub.get()), first, n);
    }
  });
  index.Done();
}

#ifndef MODULAR_BUILD
inline
#endif
void ScoreExl3(Index& index, Exl3Head h, const __half* x, Plan plan, bool audit) {
  Dispatch(h.bits, [&]<int Bits>() {
    Evaluate(index, x, plan, audit, [&](View v, int seeds) {
      RescoreExl3<Bits><<<seeds ? seeds : v.rows / 128, 256>>>(v, h, x, seeds != 0);
    });
  });
}
}  // namespace crucible::rabitq
