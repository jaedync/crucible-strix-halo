// SPDX-License-Identifier: Apache-2.0
// Pure-host KV cache state, memory sizing, and rollback snapshot helpers for Muse-Glimmer-1.5.
#pragma once

#include "geometry.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace crucible::muse_glimmer {

inline constexpr size_t kMuseKvPageTokens = 64;

inline constexpr size_t MuseKvTableEntries(size_t ctx) noexcept {
  // A speculative block may need one page past the committed prefix.
  return (ctx + kMuseKvPageTokens - 1) / kMuseKvPageTokens + 1;
}

#ifdef __HIPCC__
#define MUSE_KV_HD __host__ __device__ __forceinline__
#else
#define MUSE_KV_HD inline
#endif

template <class Kv>
struct MuseKvRow {
  Kv* k;
  Kv* v;
};

// The keys from first on in one contiguous block: a whole flat cache or ring, or one page of a paged cache.
template <class Kv>
struct MuseKvPage {
  Kv* k;
  Kv* v;
  size_t first;

  MUSE_KV_HD MuseKvRow<Kv> At(size_t pos, int dim) const noexcept {
    const size_t off = (pos - first) * dim;
    return {k + off, v + off};
  }
};

// HIP graphs retain the table address, never a physical page address. The same
// view also covers flat layers, sliding rings and speculative sliding rows.
template <class Kv>
struct MuseKvView {
  Kv* k = nullptr;
  Kv* v = nullptr;
  uint8_t* const* pages = nullptr;
  int visit = 0;

  MUSE_KV_HD MuseKvRow<Kv> At(size_t pos, int dim) const noexcept {
    if (!pages) return {k + pos * dim, v + pos * dim};
    // Each page stores [full visit][K then V][token][channel].
    Kv* page = reinterpret_cast<Kv*>(pages[pos / kMuseKvPageTokens]);
    const size_t plane = size_t(kMuseKvPageTokens) * dim;
    Kv* key = page + 2 * visit * plane + (pos % kMuseKvPageTokens) * dim;
    return {key, key + plane};
  }

  // The block of key pos. A kernel can read the table entry of a page one tile early. The cache must hold key pos.
  MUSE_KV_HD MuseKvPage<Kv> Page(size_t pos, int dim) const noexcept {
    if (!pages) return {k, v, 0};
    const size_t first = pos - pos % kMuseKvPageTokens;
    const auto row = At(first, dim);
    return {row.k, row.v, first};
  }

  MUSE_KV_HD MuseKvRow<Kv> Current(int pos, int row, int cap, int dim, bool full,
                                    const MuseKvView& stage) const noexcept {
    if (full) return At(pos + row, dim);
    if (stage.k) return stage.At(row, dim);
    return At((pos + row) % cap, dim);
  }

  MUSE_KV_HD void CopyChannel(int dst, int src, int dim, int c) const noexcept {
    const auto from = At(src, dim);
    const auto to = At(dst, dim);
    to.k[c] = from.k[c];
    to.v[c] = from.v[c];
  }
};

#undef MUSE_KV_HD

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

  std::shared_ptr<uint8_t*[]> page_table;

  MuseGlimmerCpuState(const MuseGlimmerGeometry& g, int ctx, bool paged = false)
      : geom(g), max_ctx(ctx), swa_cap(std::min(g.sliding_window, ctx)) {
    if (!g.IsValid() || ctx <= 0 || ctx > g.max_context) {
      throw std::invalid_argument("muse_glimmer: invalid CPU state geometry or context");
    }
    const size_t swa_n = size_t(g.TotalSlidingLayers()) * size_t(swa_cap) * size_t(g.KvDim());
    const size_t full_n = size_t(g.TotalFullLayers()) * size_t(max_ctx) * size_t(g.KvDim());
    swa_k.assign(swa_n, 0.0f);
    swa_v.assign(swa_n, 0.0f);
    if (paged) {
      page_table = std::make_shared<uint8_t*[]>(MuseKvTableEntries(max_ctx));
      return;
    }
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
      if (page_table) return MuseKvView<float>{nullptr, nullptr, page_table.get(), int(fi)}.At(p, int(kv)).k;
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
      if (page_table) return MuseKvView<float>{nullptr, nullptr, page_table.get(), int(fi)}.At(p, int(kv)).v;
      return full_v.data() + (fi * size_t(max_ctx) + size_t(p)) * kv;
    }
    const size_t si = size_t(geom.SlidingLayerIndex(layer));
    return swa_v.data() + (si * size_t(swa_cap) + size_t(p % swa_cap)) * kv;
  }

  const float* ValRow(int layer, int p) const noexcept {
    return const_cast<MuseGlimmerCpuState*>(this)->ValRow(layer, p);
  }
};

// Keep patches in window order through the tower. Full attention uses the same permutation
// of queries, keys and values. The final shuffle therefore also undoes the window permutation.
struct VisionPatch {
  int raster, begin, end;
  int position[4];
  float weight[4];
};

inline VisionPatch MakeVisionPatch(const VisionGrid& grid, int side, int raster, int begin, int end) {
  VisionPatch p{raster, begin, end, {}, {}};
  // HF interpolates grid_thw[:, [0,2,1]] and flattens it, including on rectangular inputs.
  const float y = (float(raster / grid.rows) + 0.5f) * side / grid.cols - 0.5f;
  const float x = (float(raster % grid.rows) + 0.5f) * side / grid.rows - 0.5f;
  const int top = int(std::floor(y)), left = int(std::floor(x));
  for (int i = 0; i < 4; ++i) {
    const int r = top + i / 2, c = left + i % 2;
    if (r < 0 || r >= side || c < 0 || c >= side) continue;  // zero padding, not edge replication
    p.position[i] = r * side + c;
    p.weight[i] = (i / 2 ? y - top : 1 - (y - top)) * (i % 2 ? x - left : 1 - (x - left));
  }
  return p;
}

inline std::vector<VisionPatch> VisionWindows(const VisionGrid& grid, const VisionGeometry& v) {
  std::vector<VisionPatch> patches;
  patches.reserve(grid.patches);
  for (int y = 0; y < grid.rows; y += v.side) {
    for (int x = 0; x < grid.cols; x += v.side) {
      const int h = std::min(v.side, grid.rows - y), w = std::min(v.side, grid.cols - x);
      const int start = int(patches.size());
      for (int j = 0; j < h * w; ++j) {
        const int raster = (y + j / w) * grid.cols + x + j % w;
        patches.push_back(MakeVisionPatch(grid, v.side, raster, start, start + h * w));
      }
    }
  }
  return patches;
}

struct VisionSpan {
  size_t offset;  // Relative to this prefill chunk, after the normal token lookup.
  std::span<const float> rows;
};

inline void CheckVisionSpans(std::span<const VisionSpan> images, std::span<const int> ids, int hidden) {
  size_t end = 0;
  const auto& v = hidden == kTinyVision.text ? kTinyVision : kMuseVision;
  for (const auto& image : images) {
    const size_t n = image.rows.size() / v.text;
    if (hidden != v.text || image.offset < end || image.offset > ids.size() || n == 0 || n > ids.size() - image.offset ||
        image.rows.size() % v.text) throw std::invalid_argument("muse_glimmer: invalid image span");
    end = image.offset + n;
    for (int id : ids.subspan(image.offset, n)) {
      if (id != v.image_id) throw std::invalid_argument("muse_glimmer: expected an image placeholder");
    }
  }
}

}  // namespace crucible::muse_glimmer
