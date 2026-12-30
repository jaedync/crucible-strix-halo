// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernels/head_screen.h"
#include "../../exl3/rabitq_gpu.h"

namespace crucible::nemochonk::kernels::screen {
// Use the live fitted scales and packed integers, not the original BF16
// checkpoint: these are the matrices that the dense decode evaluates.
static __global__ void DenseRows(g64::Matrix hi, g64::Matrix lo, int first, float* out) {
  const int id = first + blockIdx.x;
  for (int j = threadIdx.x; j < kScreenWidth; j += 256) {
    float value;
    if (id < hi.n) {
      const int i = id * kScreenWidth + j;
      value = int8_t(hi.values[i]) * format::Expand(hi.scales[i / 64]);
    } else {
      const g64::Block<6> b(lo, id - hi.n, j & ~15);
      value = b.Value(j % 16) * b.scale;
    }
    out[blockIdx.x * kScreenWidth + j] = value;
  }
}

static __global__ void ExactRows(g64::Matrix hi, g64::Matrix lo, const float* input,
                                rabitq::View v, bool seed) {
  const int i = blockIdx.x * 4 + threadIdx.x / 32;
  const int id = seed ? v.x->seeds[i] : i;
  if (!seed && !v.chosen[id] && !v.audit) return;
  const float score = Score(hi, lo, input, id);
  if (!(threadIdx.x % 32)) v.exact[id] = score;
}

inline void Init(rabitq::Index& index, g64::Matrix hi, g64::Matrix lo, const char* path) {
  if (!g64::HeadShape(hi, lo) || hi.n + lo.n != vocab || !lo.row_major)
    throw std::invalid_argument("unsupported RaBitQ target shape");
  const size_t high = size_t(hi.n) * hi.k, low = size_t(lo.n) * lo.k;
  const auto key = rabitq::WeightKey({{hi.values, high}, {hi.scales, high / 32},
                                      {lo.values, low * 3 / 4}, {lo.scales, low / 16}});
#ifdef RABITQ_BENCH
  if (rabitq::bench::mode == rabitq::bench::Mode::Calibrate) { index.key = key; return; }
#endif
  index.Init(kScreenWidth, vocab, path, key);
  constexpr int tile = 4096;
  static_assert(vocab % tile == 0);
  auto rows = rabitq::Allocate(tile * kScreenWidth * sizeof(float));
  auto sub = rabitq::Allocate(tile * index.view.rank * sizeof(float));
  rabitq::Check(hipMemsetAsync(index.view.packet, 0, offsetof(rabitq::Packet, items)));
  for (int first = 0; first < vocab; first += tile) {
    DenseRows<<<tile, 256>>>(hi, lo, first, static_cast<float*>(rows.get()));
    rabitq::Encode(index.view, static_cast<float*>(rows.get()), static_cast<float*>(sub.get()), first, tile);
  }
  index.Done();
}

inline bool TryRabitq(rabitq::Index& index, rabitq::Request& req, g64::Matrix hi, g64::Matrix lo,
                      const float* input, float* prior, Table* table) {
#ifdef RABITQ_BENCH
  if (rabitq::bench::mode == rabitq::bench::Mode::Calibrate) rabitq::bench::Record(index, kScreenWidth, input);
#endif
  if (!index.ready || !rabitq::UseIndex() || !req.plan.enabled) return false;
  rabitq::Evaluate(index, input, req.plan, rabitq::Auditing(), [&](rabitq::View v, bool seed) {
    ExactRows<<<(seed ? rabitq::kSeeds : vocab) / 4, 128>>>(hi, lo, input, v, seed);
  });
#ifdef RABITQ_BENCH
  rabitq::bench::Observe(index.result);
  if (rabitq::Auditing()) return false;
#endif
  if (index.Winner() < 0) return false;
  // Preserve the ordinary draft prior and a lazy exact readout separately.
  rabitq::Check(hipMemcpyAsync(prior, index.view.rough, vocab * sizeof(float), hipMemcpyDeviceToDevice));
  rabitq::Check(hipMemcpyAsync(table->hidden, input, kScreenWidth * sizeof(float), hipMemcpyDeviceToDevice));
  req.packet = &index.result;
  return true;
}
}  // namespace crucible::nemochonk::kernels::screen
