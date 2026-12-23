// SPDX-License-Identifier: Apache-2.0
// Pure-host KV cache state, memory sizing, and rollback snapshot helpers for Muse-Glimmer-1.5.
#pragma once

#include "geometry.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace crucible::muse_glimmer {

enum class KvFormat : uint8_t {
  kF32 = 0,
  kBf16 = 1,
};

inline constexpr size_t KvElementBytes(KvFormat fmt) noexcept {
  return fmt == KvFormat::kBf16 ? sizeof(uint16_t) : sizeof(float);
}

// Per-stream target KV cache bytes: 39 SWA-2048 ring layers + 13 full-context global layers.
inline constexpr uint64_t TargetKvBytes(const MuseGlimmerGeometry& g, int max_ctx, KvFormat fmt) noexcept {
  if (!g.IsValid() || max_ctx <= 0) return 0;
  const uint64_t swa_cap = uint64_t(max_ctx < g.sliding_window ? max_ctx : g.sliding_window);
  const uint64_t row_bytes = 2ULL * uint64_t(g.KvDim()) * uint64_t(KvElementBytes(fmt));
  const uint64_t swa_bytes = uint64_t(g.TotalSlidingLayers()) * swa_cap * row_bytes;
  const uint64_t full_bytes = uint64_t(g.TotalFullLayers()) * uint64_t(max_ctx) * row_bytes;
  return swa_bytes + full_bytes;
}

// Pure-host FP32 KV cache for CPU reference verification and rollback tests.
// Sliding layers store a ring of size min(sliding_window, max_ctx); global layers store [max_ctx].
struct MuseGlimmerCpuState {
  MuseGlimmerGeometry geom;
  int max_ctx = 0;
  int swa_cap = 0;
  int pos = 0;
  std::vector<float> swa_k;   // [TotalSlidingLayers][swa_cap][KvDim]
  std::vector<float> swa_v;   // [TotalSlidingLayers][swa_cap][KvDim]
  std::vector<float> full_k;  // [TotalFullLayers][max_ctx][KvDim]
  std::vector<float> full_v;  // [TotalFullLayers][max_ctx][KvDim]

  MuseGlimmerCpuState(const MuseGlimmerGeometry& g, int ctx)
      : geom(g), max_ctx(ctx), swa_cap(std::min(g.sliding_window, ctx)) {
    if (!g.IsValid() || ctx <= 0 || ctx > g.max_context) {
      throw std::invalid_argument("muse_glimmer: invalid CPU state geometry or context");
    }
    const size_t swa_n = size_t(g.TotalSlidingLayers()) * size_t(swa_cap) * size_t(g.KvDim());
    const size_t full_n = size_t(g.TotalFullLayers()) * size_t(max_ctx) * size_t(g.KvDim());
    swa_k.assign(swa_n, 0.0f);
    swa_v.assign(swa_n, 0.0f);
    full_k.assign(full_n, 0.0f);
    full_v.assign(full_n, 0.0f);
  }

  void Reset() noexcept {
    pos = 0;
    std::fill(swa_k.begin(), swa_k.end(), 0.0f);
    std::fill(swa_v.begin(), swa_v.end(), 0.0f);
    std::fill(full_k.begin(), full_k.end(), 0.0f);
    std::fill(full_v.begin(), full_v.end(), 0.0f);
  }

  float* KeyRow(int layer, int p) noexcept {
    const size_t kv = size_t(geom.KvDim());
    if (geom.IsFullAttn(layer)) {
      const size_t fi = size_t(geom.FullLayerIndex(layer));
      return full_k.data() + (fi * size_t(max_ctx) + size_t(p)) * kv;
    }
    const size_t si = size_t(geom.SlidingLayerIndex(layer));
    return swa_k.data() + (si * size_t(swa_cap) + size_t(p % swa_cap)) * kv;
  }

  const float* KeyRow(int layer, int p) const noexcept {
    return const_cast<MuseGlimmerCpuState*>(this)->KeyRow(layer, p);
  }

  float* ValRow(int layer, int p) noexcept {
    const size_t kv = size_t(geom.KvDim());
    if (geom.IsFullAttn(layer)) {
      const size_t fi = size_t(geom.FullLayerIndex(layer));
      return full_v.data() + (fi * size_t(max_ctx) + size_t(p)) * kv;
    }
    const size_t si = size_t(geom.SlidingLayerIndex(layer));
    return swa_v.data() + (si * size_t(swa_cap) + size_t(p % swa_cap)) * kv;
  }

  const float* ValRow(int layer, int p) const noexcept {
    return const_cast<MuseGlimmerCpuState*>(this)->ValRow(layer, p);
  }
};

}  // namespace crucible::muse_glimmer
