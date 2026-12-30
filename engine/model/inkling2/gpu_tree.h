// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gpu_forward.h"

namespace crucible::inkling2 {
// Full attention writes into unused context rows. Sliding KV and the four
// convolution matrices stay in the existing rollback buffer until acceptance.
// The sampler starts after the last layer, so its chunk IDs can hold the map.
inline void EnqueueTreeGpu(const Inkling2DeviceWeights& dw, const dflash::Tree& tree,
                           const dflash::TreePaths& paths, Inkling2DeviceState& st,
                           Inkling2DeviceWorkspace& ws, Inkling2VerifyStaging& stage,
                           DFlashTapBuffer taps, hipStream_t stream) {
  constexpr auto mode = ForwardLogitsMode::kAllRows;
  const auto input = tree.Inputs();
  ValidateForwardTokensGpu(dw, input, st, ws, true, mode, nullptr, &stage, taps);
  ws.pass_wait.Begin(false);
  static_assert(sizeof(paths) <= sizeof(int) * Inkling2DeviceWorkspace::kSampleMaxRows *
                                 Inkling2DeviceWorkspace::kSampleChunks);
  auto* map = reinterpret_cast<dflash::TreePaths*>(ws.sample_chunk_ids);
  HIP_OK(hipMemcpyAsync(map, &paths, sizeof(paths), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(ws.tokens, input.data(), input.size_bytes(), hipMemcpyHostToDevice, stream));
  EnqueueForwardBody(dw, tree.count, st.pos, nullptr, st, ws, true, nullptr, stream, mode, 0,
                     nullptr, &stage, taps, {}, BranchRows{map});
  stage.source = &st;
  stage.pos = st.pos;
  stage.rows = tree.count;
}

// Each launch copies one lateral row in all visits. The usual spine needs
// no launch. Within a column the packed layouts match CommitVerifyPrefix.
template<class Kv>
__global__ void InklingCompactTreeKernel(float* conv, Kv* swa, Kv* full,
                                         int apps, int sliding, int kv, int d, int stride,
                                         int context, int pos, int dst, int src, uint8_t* const* table) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int matrix = blockIdx.y;
  if (matrix < 4 * apps) {
    const int group = matrix % 4;
    const int width = group < 2 ? kv : d;
    if (c >= width || !conv) return;
    const size_t base = size_t(matrix / 4) * 2 * (kv + d) + (group < 2 ? group * kv : 2 * kv + (group - 2) * d);
    float* channel = conv + base * stride + c;
    channel[dst * width] = channel[src * width];
  } else if (c < kv) {
    const int i = matrix - 4 * apps;
    if (i < sliding) {
      Kv* channel = swa + size_t(i) * kv * stride + c;
      channel[dst * kv] = channel[src * kv];
    } else {
      // A lateral branch can move from an overflow page into the previous page.
      const int plane = i - sliding;
      const KvPages pages{table, plane / 2};
      Kv* k = table ? nullptr : full + size_t(plane / 2) * 2 * context * kv;
      Kv* v = table ? nullptr : k + size_t(context) * kv;
      const auto from = pages.Row(k, v, pos + src, kv);
      const auto to = pages.Row(k, v, pos + dst, kv);
      if (plane % 2) to.v[c] = from.v[c];
      else to.k[c] = from.k[c];
    }
  }
}

inline void CompactTreeGpu(Inkling2DeviceState& st, Inkling2VerifyStaging& stage, DFlashTapBuffer taps,
                           const dflash::TreePaths& paths, int last, hipStream_t stream) {
  if ((taps.rows != nullptr) != (taps.geom != nullptr))
    throw std::invalid_argument("inkling2: half-initialized DFlash tap buffer");
  const auto& g = st.geom;
  const int kv = g.kv_heads * g.head_dim;
  const int sliding = 2 * g.TotalSlidingApps();
  const int cap = std::min(g.sliding_window, st.max_ctx);
  const dim3 grid((std::max(kv, g.hidden) + 255) / 256, 6 * g.LogicalApps());
  paths.Compact(last, [&](int dst, int src) {
    WithKvElement(st.kv_format, [&]<class Kv>() {
      auto* full = st.page_table ? nullptr : reinterpret_cast<Kv*>(st.kv_arena.base) + size_t(sliding) * kv * cap;
      InklingCompactTreeKernel<Kv><<<grid, 256, 0, stream>>>(
          reinterpret_cast<float*>(stage.conv.base), reinterpret_cast<Kv*>(stage.swa.base), full,
          g.LogicalApps(), sliding, kv, g.hidden, stage.max_rows, st.max_ctx, st.pos, dst, src, st.page_table);
    });
    HIP_OK(hipGetLastError());
    if (taps.rows) {
      if (dst >= taps.capacity || src >= taps.capacity)
        throw std::out_of_range("inkling2: DFlash tap buffer too small for tree compaction");
      const size_t width = taps.geom->FeatureWidth();
      HIP_OK(hipMemcpyAsync(taps.rows + dst * width, taps.rows + src * width, width * sizeof(float),
                            hipMemcpyDeviceToDevice, stream));
    }
  });
}
}  // namespace crucible::inkling2
