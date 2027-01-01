// SPDX-License-Identifier: Apache-2.0
// HIP device KV state, prefix cache snapshots, verify staging, target workspace, and DFlash 2 state/workspace
// for Meta Muse-Glimmer-1.5-30B (gfx1151). Pure HIP runtime API only (zero __global__ kernels).
#pragma once

#include "../../runtime/dflash_tree.h"
#include "dflash_geometry.h"
#include "geometry.h"
#include "gpu_arena.h"
#include "../../runtime/pass_wait.h"
#include "state.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <list>
#include <memory>
#include <stdexcept>
#include <vector>

namespace crucible::muse_glimmer {

inline constexpr int kSampleChunks = 32;
inline constexpr int kDFlashTopKChunks = 64;  // 202048 / 64 = 3157 -> 13 floats/thread (0 VGPR spills)
inline constexpr int kSampleMaxRows = 256;  // supports C=8 x 32 tree rows!
inline constexpr int kSplitKvMaxSplits = 16;

struct SlotMeta8 {
  int pos[kMaxSlotBatch] = {};
  int swa_cap[kMaxSlotBatch] = {};
  // Packed linear verify uses stride zero. Upload fresh offsets on each replay.
  int offset[kMaxSlotBatch + 1] = {};

  __device__ int Slot(int row, int stride) const {
    if (stride) return row / stride;
    int b = 0;
    while (row >= offset[b + 1]) ++b;
    return b;
  }

  __device__ int Base(int b, int stride) const { return stride ? b * stride : offset[b]; }
  __device__ int Rows(int b, int stride) const { return stride ? stride : offset[b + 1] - offset[b]; }
};

struct MuseDFlashBatchMeta8 {
  bool confidence = false;
  int pos[kMaxSlotBatch] = {};
  int ctx_rows[kMaxSlotBatch] = {};
  int anchor[kMaxSlotBatch] = {};
  float temperature[kMaxSlotBatch] = {};
  uint64_t seed[kMaxSlotBatch] = {};
};

// Per-request device KV cache:
//   - 39 SWA-2048 ring layers (fixed size: TotalSlidingLayers * swa_cap * 2 * KvDim * elem_bytes)
//   - 13 Global full-attention layers (TotalFullLayers * max_ctx * 2 * KvDim * elem_bytes)
// Paged states keep only SWA in kv_arena. The pool owns the full pages.
// Flat layout inside kv_arena:
//   [swa_k: TotalSlidingLayers * swa_cap * KvDim]
//   [swa_v: TotalSlidingLayers * swa_cap * KvDim]
//   [full_k: TotalFullLayers * max_ctx * KvDim]
//   [full_v: TotalFullLayers * max_ctx * KvDim]
struct MuseDeviceState {
  MuseGlimmerGeometry geom;
  int max_ctx = 0;
  int swa_cap = 0;
  int pos = 0;
  KvFormat kv_format = KvFormat::kBf16;
  DeviceArena kv_arena;
  DeviceArena table_arena;
  uint8_t** page_table = nullptr;
  void* swa_k = nullptr;
  void* swa_v = nullptr;
  void* full_k = nullptr;
  void* full_v = nullptr;

  MuseDeviceState(const MuseGlimmerGeometry& g, int ctx, KvFormat fmt = KvFormat::kBf16, bool paged = false)
      : geom(g), max_ctx(ctx), swa_cap(std::min(g.sliding_window, ctx)), kv_format(fmt) {
    if (!g.IsValid() || ctx <= 0 || ctx > g.max_context) {
      throw std::invalid_argument("muse_glimmer: invalid device state geometry or context");
    }
    const size_t eb = KvElementBytes(fmt);
    const size_t kv_row_b = CheckedMulBytes(size_t(g.KvDim()), eb);
    const size_t swa_bytes = CheckedMul3(size_t(g.TotalSlidingLayers()), size_t(swa_cap), kv_row_b);
    const size_t full_bytes = paged ? 0 : CheckedMul3(size_t(g.TotalFullLayers()), size_t(max_ctx), kv_row_b);
    const size_t arena_bytes = CheckedAddBytes(
        CheckedMulBytes(2, Align256(swa_bytes)), CheckedMulBytes(2, Align256(full_bytes)));
    kv_arena = DeviceArena(arena_bytes);
    swa_k = kv_arena.AllocBytes(swa_bytes);
    swa_v = kv_arena.AllocBytes(swa_bytes);
    if (paged) {
      table_arena = DeviceArena(CheckedMulBytes(MuseKvTableEntries(ctx), sizeof(*page_table)));
      page_table = reinterpret_cast<uint8_t**>(table_arena.base);
      HIP_OK(hipMemset(table_arena.base, 0, table_arena.capacity));
    } else {
      full_k = kv_arena.AllocBytes(full_bytes);
      full_v = kv_arena.AllocBytes(full_bytes);
    }
    HIP_OK(hipMemset(kv_arena.base, 0, kv_arena.capacity));
  }

  void Reset(hipStream_t stream = nullptr) {
    pos = 0;
    if (stream) HIP_OK(hipMemsetAsync(kv_arena.base, 0, kv_arena.capacity, stream));
    else HIP_OK(hipMemset(kv_arena.base, 0, kv_arena.capacity));
  }

  template <class Kv>
  Kv* SwaK(int layer) const noexcept {
    return reinterpret_cast<Kv*>(swa_k) + size_t(geom.SlidingLayerIndex(layer)) * size_t(swa_cap) * size_t(geom.KvDim());
  }
  template <class Kv>
  Kv* SwaV(int layer) const noexcept {
    return reinterpret_cast<Kv*>(swa_v) + size_t(geom.SlidingLayerIndex(layer)) * size_t(swa_cap) * size_t(geom.KvDim());
  }
  template <class Kv>
  MuseKvView<Kv> LayerKv(int layer) const noexcept {
    const int visit = geom.FullLayerIndex(layer);
    if (visit < 0) return {SwaK<Kv>(layer), SwaV<Kv>(layer)};
    if (page_table) return {nullptr, nullptr, page_table, visit};
    const size_t off = size_t(visit) * max_ctx * geom.KvDim();
    return {static_cast<Kv*>(full_k) + off, static_cast<Kv*>(full_v) + off};
  }
};

// Rollback staging buffer for speculative verify (linear up to 16 rows or rooted tree up to 32 rows).
// Sliding layers write speculative rows here and commit only the accepted prefix into the wrapping ring.
// Global full-attention layers write directly into unused context rows [pos .. pos + rows) and compact on accept.
struct MuseVerifyStaging {
  MuseGlimmerGeometry geom;
  int max_rows = 0;
  KvFormat kv_format = KvFormat::kBf16;
  DeviceArena swa_arena;
  void* swa_k = nullptr;  // [TotalSlidingLayers][max_rows][KvDim]
  void* swa_v = nullptr;  // [TotalSlidingLayers][max_rows][KvDim]
  const MuseDeviceState* source = nullptr;
  int pos = 0;
  int rows = 0;

  MuseVerifyStaging(const MuseGlimmerGeometry& g, int cap_rows, KvFormat fmt = KvFormat::kBf16)
      : geom(g), max_rows(cap_rows), kv_format(fmt) {
    if (!g.IsValid() || cap_rows < 2 || cap_rows > dflash::kTreeRows) {
      throw std::invalid_argument("muse_glimmer: invalid verify staging dimensions");
    }
    const size_t eb = KvElementBytes(fmt);
    const size_t kv_row_b = CheckedMulBytes(size_t(g.KvDim()), eb);
    const size_t bytes = CheckedMul3(size_t(g.TotalSlidingLayers()), size_t(cap_rows), kv_row_b);
    swa_arena = DeviceArena(CheckedMulBytes(2, Align256(bytes)));
    swa_k = swa_arena.AllocBytes(bytes);
    swa_v = swa_arena.AllocBytes(bytes);
  }

  template <class Kv>
  Kv* SwaK(int layer) const noexcept {
    return reinterpret_cast<Kv*>(swa_k) + size_t(geom.SlidingLayerIndex(layer)) * size_t(max_rows) * size_t(geom.KvDim());
  }
  template <class Kv>
  Kv* SwaV(int layer) const noexcept {
    return reinterpret_cast<Kv*>(swa_v) + size_t(geom.SlidingLayerIndex(layer)) * size_t(max_rows) * size_t(geom.KvDim());
  }
};

// Per-request DFlash 2 device state: BF16 SWA-2048 K/V ring + deferred tap staging for batched AR bursts.
struct MuseDFlashDeviceState {
  MuseGlimmerDFlashGeometry geom;
  DeviceArena arena;
  uint16_t* k = nullptr;
  uint16_t* v = nullptr;
  int end = 0;
  int valid = 0;

  static constexpr int kPendingCap = 128;
  float* pending_taps = nullptr;
  int pending_pos0 = 0;
  int pending_count = 0;

  struct Plan {
    size_t kv_bytes, pending_bytes;
    size_t Total() const { return CheckedAddBytes(CheckedMulBytes(2, Align256(kv_bytes)), Align256(pending_bytes)); }
  };
  static Plan Size(const MuseGlimmerDFlashGeometry& g) {
    if (!g.IsValid()) throw std::invalid_argument("muse_glimmer dflash: invalid device state geometry");
    const size_t kv_row_b = CheckedMulBytes(size_t(g.KvDim()), sizeof(uint16_t));
    return {CheckedMul3(size_t(g.layers), size_t(g.sliding_window), kv_row_b),
            CheckedMul3(size_t(kPendingCap), size_t(g.FeatureWidth()), sizeof(float))};
  }

  explicit MuseDFlashDeviceState(const MuseGlimmerDFlashGeometry& g) : geom(g) {
    const auto plan = Size(g);
    const auto [kv_bytes, pend_bytes] = plan;
    arena = DeviceArena(plan.Total());
    k = reinterpret_cast<uint16_t*>(arena.AllocBytes(kv_bytes));
    v = reinterpret_cast<uint16_t*>(arena.AllocBytes(kv_bytes));
    pending_taps = reinterpret_cast<float*>(arena.AllocBytes(pend_bytes));
    HIP_OK(hipMemset(arena.base, 0, arena.capacity));
  }

  uint16_t* KRing(int layer) const noexcept {
    return k + size_t(layer) * size_t(geom.sliding_window) * size_t(geom.KvDim());
  }
  uint16_t* VRing(int layer) const noexcept {
    return v + size_t(layer) * size_t(geom.sliding_window) * size_t(geom.KvDim());
  }
  int RowsAt(int pos) const noexcept { return end == pos ? valid : 0; }
  void Reset() noexcept { end = valid = pending_pos0 = pending_count = 0; }
  void ClearPending() noexcept { pending_pos0 = pending_count = 0; }
  float* EnsurePendingRow(int pos) {
    if (pending_count >= kPendingCap) throw std::logic_error("muse_glimmer dflash: pending tap overflow");
    if (pending_count == 0) pending_pos0 = pos;
    float* row = pending_taps + size_t(pending_count) * size_t(geom.FeatureWidth());
    ++pending_count;
    return row;
  }
  void Commit(int pos0, int n) noexcept {
    valid = std::min(geom.sliding_window, RowsAt(pos0) + n);
    end = pos0 + n;
  }
};

// GPU prefix cache entry storing target SWA rings + exact global prefix [0..pos) + optional DFlash2 KV ring.
struct MusePrefixSnapshot {
  std::array<uint8_t, 32> tenant{};
  std::vector<int> tokens;
  int pos = 0;
  KvFormat kv_format = KvFormat::kBf16;
  DeviceArena arena;
  void* swa_k = nullptr;
  void* swa_v = nullptr;
  void* full_k = nullptr;
  void* full_v = nullptr;
  uint16_t* df_k = nullptr;
  uint16_t* df_v = nullptr;
  int df_valid = 0;
  size_t bytes = 0;
};

struct MusePrefixCache {
  size_t max_bytes = 0;
  size_t used_bytes = 0;
  std::list<MusePrefixSnapshot> entries;  // MRU at front

  explicit MusePrefixCache(size_t cap_bytes = 0) : max_bytes(cap_bytes) {}

  size_t SnapshotBytes(const MuseGlimmerGeometry& g, int pos, KvFormat fmt,
                       const MuseGlimmerDFlashGeometry* dg) const {
    if (pos < 0) throw std::invalid_argument("muse_glimmer: negative snapshot position");
    const size_t eb = KvElementBytes(fmt);
    const size_t kv_row_b = CheckedMulBytes(size_t(g.KvDim()), eb);
    const size_t swa_rows = size_t(std::min(pos, g.sliding_window));
    const size_t swa_b = CheckedMul3(size_t(g.TotalSlidingLayers()), swa_rows, kv_row_b);
    const size_t full_b = CheckedMul3(size_t(g.TotalFullLayers()), size_t(pos), kv_row_b);
    size_t tot = CheckedAddBytes(CheckedMulBytes(2, Align256(swa_b)), CheckedMulBytes(2, Align256(full_b)));
    if (dg) {
      const size_t df_rows = size_t(std::min(pos, dg->sliding_window));
      const size_t df_row_b = CheckedMulBytes(size_t(dg->KvDim()), sizeof(uint16_t));
      const size_t df_b = CheckedMul3(size_t(dg->layers), df_rows, df_row_b);
      tot = CheckedAddBytes(tot, CheckedMulBytes(2, Align256(df_b)));
    }
    return tot;
  }

  void Capture(const std::array<uint8_t, 32>& tenant, const std::vector<int>& prompt_tokens,
               const MuseDeviceState& st, const MuseDFlashDeviceState* df, hipStream_t stream,
               bool refresh = false) {
    // Paged requests reuse full pages through the pool, not flat snapshots.
    if (st.page_table || max_bytes == 0 || prompt_tokens.empty() || st.pos <= 0 ||
        size_t(st.pos) != prompt_tokens.size()) return;
    const MuseGlimmerDFlashGeometry* dg = (df && df->end == st.pos) ? &df->geom : nullptr;
    const size_t need = SnapshotBytes(st.geom, st.pos, st.kv_format, dg);
    // Reuse or replace an existing exact cached prefix for the same tenant (upgrading if DFlash state is newly present).
    for (auto it = entries.begin(); it != entries.end(); ++it) {
      if (it->tenant == tenant && it->tokens == prompt_tokens) {
        if (!refresh && (need > max_bytes || !(dg && !it->df_k))) {
          entries.splice(entries.begin(), entries, it);
          return;
        }
        used_bytes -= it->bytes;
        entries.erase(it);
        break;
      }
    }
    if (need > max_bytes) return;
    while (!entries.empty() && need > max_bytes - used_bytes) {
      used_bytes -= entries.back().bytes;
      entries.pop_back();
    }

    const auto& g = st.geom;
    const size_t eb = KvElementBytes(st.kv_format);
    const size_t kv_row_b = size_t(g.KvDim()) * eb;
    const int swa_rows = std::min(st.pos, st.swa_cap);
    const size_t swa_layer_b = size_t(swa_rows) * kv_row_b;
    const size_t full_layer_b = size_t(st.pos) * kv_row_b;

    MusePrefixSnapshot snap;
    snap.tenant = tenant;
    snap.tokens = prompt_tokens;
    snap.pos = st.pos;
    snap.kv_format = st.kv_format;
    snap.arena = DeviceArena(need);
    snap.bytes = snap.arena.capacity;
    snap.swa_k = snap.arena.AllocBytes(size_t(g.TotalSlidingLayers()) * swa_layer_b);
    snap.swa_v = snap.arena.AllocBytes(size_t(g.TotalSlidingLayers()) * swa_layer_b);
    snap.full_k = snap.arena.AllocBytes(size_t(g.TotalFullLayers()) * full_layer_b);
    snap.full_v = snap.arena.AllocBytes(size_t(g.TotalFullLayers()) * full_layer_b);

    // Copy SWA ring rows [0..swa_rows) in ring-slot order so modular indexing matches identically on restore.
    const size_t dst_swa_stride = size_t(swa_rows) * kv_row_b;
    const size_t src_swa_stride = size_t(st.swa_cap) * kv_row_b;
    for (int s = 0; s < g.TotalSlidingLayers(); ++s) {
      HIP_OK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(snap.swa_k) + size_t(s) * dst_swa_stride,
                            reinterpret_cast<const uint8_t*>(st.swa_k) + size_t(s) * src_swa_stride,
                            swa_layer_b, hipMemcpyDeviceToDevice, stream));
      HIP_OK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(snap.swa_v) + size_t(s) * dst_swa_stride,
                            reinterpret_cast<const uint8_t*>(st.swa_v) + size_t(s) * src_swa_stride,
                            swa_layer_b, hipMemcpyDeviceToDevice, stream));
    }
    const size_t src_full_stride = size_t(st.max_ctx) * kv_row_b;
    for (int f = 0; f < g.TotalFullLayers(); ++f) {
      HIP_OK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(snap.full_k) + size_t(f) * full_layer_b,
                            reinterpret_cast<const uint8_t*>(st.full_k) + size_t(f) * src_full_stride,
                            full_layer_b, hipMemcpyDeviceToDevice, stream));
      HIP_OK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(snap.full_v) + size_t(f) * full_layer_b,
                            reinterpret_cast<const uint8_t*>(st.full_v) + size_t(f) * src_full_stride,
                            full_layer_b, hipMemcpyDeviceToDevice, stream));
    }
    if (dg) {
      const int df_rows = std::min(st.pos, dg->sliding_window);
      const size_t df_row_b = size_t(dg->KvDim()) * sizeof(uint16_t);
      const size_t df_layer_b = size_t(df_rows) * df_row_b;
      const size_t src_df_stride = size_t(dg->sliding_window) * df_row_b;
      snap.df_k = reinterpret_cast<uint16_t*>(snap.arena.AllocBytes(size_t(dg->layers) * df_layer_b));
      snap.df_v = reinterpret_cast<uint16_t*>(snap.arena.AllocBytes(size_t(dg->layers) * df_layer_b));
      snap.df_valid = df->valid;
      for (int l = 0; l < dg->layers; ++l) {
        HIP_OK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(snap.df_k) + size_t(l) * df_layer_b,
                              reinterpret_cast<const uint8_t*>(df->k) + size_t(l) * src_df_stride,
                              df_layer_b, hipMemcpyDeviceToDevice, stream));
        HIP_OK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(snap.df_v) + size_t(l) * df_layer_b,
                              reinterpret_cast<const uint8_t*>(df->v) + size_t(l) * src_df_stride,
                              df_layer_b, hipMemcpyDeviceToDevice, stream));
      }
    }
    used_bytes += snap.bytes;
    entries.push_front(std::move(snap));
  }

  // Finds the longest reusable prefix snapshot for the same tenant (leaving at least 1 token so the
  // last prompt token produces logits cleanly). When a snapshot never wrapped its SWA / DFlash rings
  // (snap.pos <= ring capacity), any matching leading prefix L <= snap.pos is bit-exact and reusable;
  // for longer wrapped snapshots, only full snapshot prefix matches are reused.
  int RestoreBestPrefix(const std::array<uint8_t, 32>& tenant, const std::vector<int>& prompt_tokens,
                        MuseDeviceState& st, MuseDFlashDeviceState* df, hipStream_t stream) {
    if (st.page_table || entries.empty() || prompt_tokens.size() < 2) return 0;
    const int max_usable = std::min(int(prompt_tokens.size()) - 1, st.max_ctx - 1);
    if (max_usable < 1) return 0;
    auto best = entries.end();
    int best_len = 0;
    for (auto it = entries.begin(); it != entries.end(); ++it) {
      if (it->tenant != tenant || it->kv_format != st.kv_format) continue;
      if (df && !it->df_k) continue;  // keep draft context synchronized on restore
      const int snap_len = int(it->tokens.size());
      const int lim = std::min(snap_len, max_usable);
      int lcp = 0;
      while (lcp < lim && it->tokens[size_t(lcp)] == prompt_tokens[size_t(lcp)]) ++lcp;
      const bool unwrapped = (it->pos <= st.swa_cap) && (!df || it->pos <= df->geom.sliding_window);
      const int usable = (lcp == snap_len) ? snap_len : (unwrapped ? lcp : 0);
      if (usable > best_len) {
        best_len = usable;
        best = it;
      }
    }
    if (best == entries.end() || best_len < 1) return 0;
    entries.splice(entries.begin(), entries, best);
    const MusePrefixSnapshot& snap = entries.front();
    const auto& g = st.geom;
    const size_t eb = KvElementBytes(st.kv_format);
    const size_t kv_row_b = size_t(g.KvDim()) * eb;
    const int src_swa_rows = std::min(snap.pos, g.sliding_window);
    const int copy_swa_rows = std::min(best_len, st.swa_cap);
    const size_t src_swa_stride = size_t(src_swa_rows) * kv_row_b;
    const size_t dst_swa_stride = size_t(st.swa_cap) * kv_row_b;
    const size_t copy_swa_b = size_t(copy_swa_rows) * kv_row_b;
    const size_t src_full_stride = size_t(snap.pos) * kv_row_b;
    const size_t dst_full_stride = size_t(st.max_ctx) * kv_row_b;
    const size_t copy_full_b = size_t(best_len) * kv_row_b;

    for (int s = 0; s < g.TotalSlidingLayers(); ++s) {
      HIP_OK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(st.swa_k) + size_t(s) * dst_swa_stride,
                            reinterpret_cast<const uint8_t*>(snap.swa_k) + size_t(s) * src_swa_stride,
                            copy_swa_b, hipMemcpyDeviceToDevice, stream));
      HIP_OK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(st.swa_v) + size_t(s) * dst_swa_stride,
                            reinterpret_cast<const uint8_t*>(snap.swa_v) + size_t(s) * src_swa_stride,
                            copy_swa_b, hipMemcpyDeviceToDevice, stream));
    }
    for (int f = 0; f < g.TotalFullLayers(); ++f) {
      HIP_OK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(st.full_k) + size_t(f) * dst_full_stride,
                            reinterpret_cast<const uint8_t*>(snap.full_k) + size_t(f) * src_full_stride,
                            copy_full_b, hipMemcpyDeviceToDevice, stream));
      HIP_OK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(st.full_v) + size_t(f) * dst_full_stride,
                            reinterpret_cast<const uint8_t*>(snap.full_v) + size_t(f) * src_full_stride,
                            copy_full_b, hipMemcpyDeviceToDevice, stream));
    }
    st.pos = best_len;
    if (df && snap.df_k) {
      const auto& dg = df->geom;
      const int src_df_rows = std::min(snap.pos, dg.sliding_window);
      const int copy_df_rows = std::min(best_len, dg.sliding_window);
      const size_t df_row_b = size_t(dg.KvDim()) * sizeof(uint16_t);
      const size_t src_df_stride = size_t(src_df_rows) * df_row_b;
      const size_t dst_df_stride = size_t(dg.sliding_window) * df_row_b;
      const size_t copy_df_b = size_t(copy_df_rows) * df_row_b;
      for (int l = 0; l < dg.layers; ++l) {
        HIP_OK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(df->k) + size_t(l) * dst_df_stride,
                              reinterpret_cast<const uint8_t*>(snap.df_k) + size_t(l) * src_df_stride,
                              copy_df_b, hipMemcpyDeviceToDevice, stream));
        HIP_OK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(df->v) + size_t(l) * dst_df_stride,
                              reinterpret_cast<const uint8_t*>(snap.df_v) + size_t(l) * src_df_stride,
                              copy_df_b, hipMemcpyDeviceToDevice, stream));
      }
      df->end = best_len;
      df->valid = std::min(best_len, snap.df_valid);
      df->ClearPending();
    }
    return best_len;
  }
};

// Target device workspace shared across one in-flight forward pass.
struct MuseDeviceWorkspace {
  MuseGlimmerGeometry geom;
  const VisionGeometry* vision = nullptr;  // Owned by the engine, fixed for the session.
  int max_tokens = 0;
  int max_logit_rows = 0;
  int vocab_stride = 0;
  size_t exl3_xh_cap_halves = 0;
  size_t exl3_partial_cap_floats = 0;
  size_t exl3_done_cap = 0;

  DeviceArena arena;
  DeviceArena exl3_fp16_arena;    // expanded FP16 tile buffer for large prefill (R >= 192); see ReserveFp16Tile
  int* tokens = nullptr;          // [max_tokens]
  int* pos_dev = nullptr;         // [1] device pos0 word for single-slot HIP graph replay
  SlotMeta8* meta_dev = nullptr;  // [1] device SlotMeta8 for multi-slot HIP graph replay
  float* residual = nullptr;      // [max_tokens, D]
  float* h = nullptr;             // [max_tokens, D]
  float* q = nullptr;             // [max_tokens, Q]
  float* k = nullptr;             // [max_tokens, KV]
  float* v = nullptr;             // [max_tokens, KV]
  float* gate = nullptr;          // [max_tokens, Q]
  float* attn = nullptr;          // [max_tokens, Q]
  float* o = nullptr;             // [max_tokens, D]
  float* mlp_g = nullptr;         // [max_tokens, I]
  float* mlp_u = nullptr;         // [max_tokens, I]
  float* logits = nullptr;        // [max_logit_rows, vocab_stride]
  __half* exl3_xh = nullptr;      // pre-transformed FP16 WHT-128 / panel scratch
  float* exl3_partial = nullptr;  // split-K partial sums (FrontDecode + FrontWmmaSplitK)
  unsigned* exl3_done = nullptr;  // zero-initialized per-128-col atomic completion counters
  // Split-KV scratch for long-context B=1 global attention: [q_heads, kSplitKvMaxSplits, HD + 2].
  float* split_kv_out = nullptr;
  float* split_kv_m = nullptr;
  float* split_kv_l = nullptr;
  // TreePaths device buffer for tree verify (reused safely; <= 2 KB).
  dflash::TreePaths* tree_paths = nullptr;
  // GPU argmax / keyed-noise sampler buffers (supports up to kSampleMaxRows = 256).
  int* sample_chunk_ids = nullptr;
  float* sample_chunk_vals = nullptr;
  double* sample_chunk_rates = nullptr;
  int* sample_out_ids = nullptr;
  uint64_t* sample_seeds = nullptr;
  uint64_t* sample_positions = nullptr;
  float* sample_temps = nullptr;
  crucible::runtime::PassWait<crucible::runtime::StreamEvent> pass_wait;

  uint16_t* EnsureExl3Fp16Tile(size_t halves, hipStream_t stream = nullptr) {
    const size_t need = Align256(CheckedMulBytes(halves, sizeof(uint16_t)));
    if (exl3_fp16_arena.capacity < need) {
      if (exl3_fp16_arena.base != nullptr) {
        if (stream) HIP_OK(hipStreamSynchronize(stream));
        exl3_fp16_arena.Release();
      }
      exl3_fp16_arena = DeviceArena(need);
    }
    return reinterpret_cast<uint16_t*>(exl3_fp16_arena.base);
  }

  MuseDeviceWorkspace(const MuseGlimmerGeometry& g, int max_toks, int max_log_rows, int head_stride)
      : geom(g), max_tokens(max_toks), max_logit_rows(max_log_rows), vocab_stride(head_stride) {
    if (!g.IsValid() || max_toks < 1 || max_log_rows < 1 || head_stride < g.vocab) {
      throw std::invalid_argument("muse_glimmer: invalid workspace parameters");
    }
    const size_t R = size_t(max_toks);
    const size_t R_panel = CheckedAlignUp(R, 128u);
    const size_t D = size_t(g.hidden), I = size_t(g.intermediate), Q = size_t(g.QDim()), KV = size_t(g.KvDim());
    // Pre-transformed WHT / panel scratch: supports 4-job QKVGate or mlp_down for full PanelRows(R).
    exl3_xh_cap_halves = std::max(CheckedMul3(4, R_panel, D), CheckedMulBytes(R_panel, I));
    // Split-K partials: supports FrontDecode (R=1..8) and FrontWmmaSplitK (R=9..32) across all shapes.
    const size_t qkvg = CheckedAddBytes(CheckedMulBytes(2, Q), CheckedMulBytes(2, KV));
    const size_t two_i = CheckedMulBytes(2, I);
    const size_t max_o = std::max({qkvg, two_i, size_t(head_stride)});
    exl3_partial_cap_floats = std::max({
        CheckedMulBytes(8, max_o),
        CheckedMul3(32, 2, two_i),
        CheckedMul3(32, 6, D),
        CheckedMul3(32, 4, qkvg),
    });
    exl3_done_cap = CheckedAlignUp(max_o, 128u) / 128u;

    size_t total = 0;
    auto add = [&](size_t bytes) { total = CheckedAddBytes(total, Align256(bytes)); };
    add(CheckedMulBytes(R, sizeof(int)));
    add(sizeof(int));
    add(sizeof(SlotMeta8));
    add(CheckedMul3(R, D, sizeof(float)));       // residual
    add(CheckedMul3(R, D, sizeof(float)));       // h
    add(CheckedMul3(R, Q, sizeof(float)));       // q
    add(CheckedMul3(R, KV, sizeof(float)));      // k
    add(CheckedMul3(R, KV, sizeof(float)));      // v
    add(CheckedMul3(R, Q, sizeof(float)));       // gate
    add(CheckedMul3(R, Q, sizeof(float)));       // attn
    add(CheckedMul3(R, D, sizeof(float)));       // o
    add(CheckedMul3(R, I, sizeof(float)));       // mlp_g
    add(CheckedMul3(R, I, sizeof(float)));       // mlp_u
    add(CheckedMul3(size_t(max_log_rows), size_t(head_stride), sizeof(float)));  // logits
    add(CheckedMulBytes(exl3_xh_cap_halves, sizeof(__half)));
    add(CheckedMulBytes(exl3_partial_cap_floats, sizeof(float)));
    add(CheckedMulBytes(exl3_done_cap, sizeof(unsigned)));
    add(CheckedMul3(size_t(g.q_heads), size_t(kSplitKvMaxSplits), CheckedMulBytes(size_t(g.head_dim), sizeof(float))));
    add(CheckedMul3(size_t(g.q_heads), size_t(kSplitKvMaxSplits), sizeof(float)));
    add(CheckedMul3(size_t(g.q_heads), size_t(kSplitKvMaxSplits), sizeof(float)));
    add(CheckedMulBytes(size_t(kMaxSlotBatch), sizeof(dflash::TreePaths)));
    add(CheckedMul3(size_t(kSampleMaxRows), size_t(kSampleChunks), sizeof(int)));
    add(CheckedMul3(size_t(kSampleMaxRows), size_t(kSampleChunks), sizeof(float)));
    add(CheckedMul3(size_t(kSampleMaxRows), size_t(kSampleChunks), sizeof(double)));
    add(CheckedMulBytes(size_t(kSampleMaxRows), sizeof(int)));
    add(CheckedMulBytes(size_t(kSampleMaxRows), sizeof(uint64_t)));
    add(CheckedMulBytes(size_t(kSampleMaxRows), sizeof(uint64_t)));
    add(CheckedMulBytes(size_t(kSampleMaxRows), sizeof(float)));

    arena = DeviceArena(total);
    auto alloc_f = [&](size_t count) { return reinterpret_cast<float*>(arena.AllocBytes(count * sizeof(float))); };
    tokens = reinterpret_cast<int*>(arena.AllocBytes(R * sizeof(int)));
    pos_dev = reinterpret_cast<int*>(arena.AllocBytes(sizeof(int)));
    meta_dev = reinterpret_cast<SlotMeta8*>(arena.AllocBytes(sizeof(SlotMeta8)));
    residual = alloc_f(R * D);
    h = alloc_f(R * D);
    q = alloc_f(R * Q);
    k = alloc_f(R * KV);
    v = alloc_f(R * KV);
    gate = alloc_f(R * Q);
    attn = alloc_f(R * Q);
    o = alloc_f(R * D);
    mlp_g = alloc_f(R * I);
    mlp_u = alloc_f(R * I);
    logits = alloc_f(size_t(max_log_rows) * size_t(head_stride));
    exl3_xh = reinterpret_cast<__half*>(arena.AllocBytes(exl3_xh_cap_halves * sizeof(__half)));
    exl3_partial = alloc_f(exl3_partial_cap_floats);
    exl3_done = reinterpret_cast<unsigned*>(arena.AllocBytes(exl3_done_cap * sizeof(unsigned)));
    HIP_OK(hipMemset(exl3_done, 0, exl3_done_cap * sizeof(unsigned)));
    split_kv_out = alloc_f(size_t(g.q_heads) * size_t(kSplitKvMaxSplits) * size_t(g.head_dim));
    split_kv_m = alloc_f(size_t(g.q_heads) * size_t(kSplitKvMaxSplits));
    split_kv_l = alloc_f(size_t(g.q_heads) * size_t(kSplitKvMaxSplits));
    tree_paths = reinterpret_cast<dflash::TreePaths*>(
        arena.AllocBytes(size_t(kMaxSlotBatch) * sizeof(dflash::TreePaths)));
    sample_chunk_ids = reinterpret_cast<int*>(arena.AllocBytes(size_t(kSampleMaxRows) * size_t(kSampleChunks) * sizeof(int)));
    sample_chunk_vals = alloc_f(size_t(kSampleMaxRows) * size_t(kSampleChunks));
    sample_chunk_rates = reinterpret_cast<double*>(arena.AllocBytes(size_t(kSampleMaxRows) * size_t(kSampleChunks) * sizeof(double)));
    sample_out_ids = reinterpret_cast<int*>(arena.AllocBytes(size_t(kSampleMaxRows) * sizeof(int)));
    sample_seeds = reinterpret_cast<uint64_t*>(arena.AllocBytes(size_t(kSampleMaxRows) * sizeof(uint64_t)));
    sample_positions = reinterpret_cast<uint64_t*>(arena.AllocBytes(size_t(kSampleMaxRows) * sizeof(uint64_t)));
    sample_temps = alloc_f(size_t(kSampleMaxRows));
  }
};

// Maximum expanded FP16 weight tile size (256M halves = 512 MiB; covers mlp_gate/up/down = 254 MiB
// while keeping huge lm_head out of the expanded FP16 path if kAllRows is ever requested at R >= 192).
inline constexpr size_t kMaxFp16ExpandHalves = 256u * 1024u * 1024u;

inline size_t MaxLayerFp16Halves(const MuseGlimmerGeometry& g) noexcept {
  return std::max({size_t(g.hidden) * size_t(g.intermediate),
                   size_t(g.hidden) * size_t(g.QDim()),
                   size_t(g.hidden) * size_t(g.KvDim())});
}

inline uint16_t* MaybeEnsureFp16TileSingle(MuseDeviceWorkspace& ws, const MuseLinearRef& lin, int rows, bool exact,
                                           hipStream_t stream) {
  if (exact || rows < 192 || !lin.IsExl3() || lin.front_s < 1 || !IsMuseFrontExl3K(lin.k)) return nullptr;
  const size_t elems = size_t(lin.in_dim) * size_t(lin.out_dim);
  if (elems == 0 || elems > kMaxFp16ExpandHalves) return nullptr;
  const size_t target = std::max(elems, std::min(kMaxFp16ExpandHalves, MaxLayerFp16Halves(ws.geom)));
  return ws.EnsureExl3Fp16Tile(target, stream);
}

// Allocates the FP16 tile at session start, because the startup memory check (muse_fit.rs) counts it there. Without this
// call the first pass of 192 rows or more allocates 254 MiB in a warm process, where free memory can be low (#431).
inline void ReserveFp16Tile(MuseDeviceWorkspace& ws, const MuseDeviceWeights& dw, bool exact) {
  for (const MuseDeviceLayer& dl : dw.layers) {
    for (const MuseLinearRef* lin : {&dl.q_proj, &dl.o_proj, &dl.mlp_gate, &dl.mlp_down}) {
      if (MaybeEnsureFp16TileSingle(ws, *lin, ws.max_tokens, exact, nullptr)) return;
    }
  }
}

// DFlash 2 drafter workspace (supports block_size <= 16 and slot batching C = 1..8).
struct MuseDFlashDeviceWorkspace {
  MuseGlimmerDFlashGeometry geom;
  int max_commit_rows = 0;
  int max_batch = 1;
  int logits_stride_cap = 0;
  DeviceArena arena;
  float *ctx_taps = nullptr, *ctx_proj = nullptr, *ctx_hidden = nullptr, *ctx_k = nullptr, *ctx_v = nullptr;
  int* tokens = nullptr;
  float *res = nullptr, *h = nullptr, *y = nullptr, *m = nullptr, *cp = nullptr, *mp = nullptr;
  float *q = nullptr, *kb = nullptr, *vb = nullptr, *att = nullptr, *gate = nullptr, *up = nullptr, *hid = nullptr;
  float* logits = nullptr;
  int* tmp_ids = nullptr;
  float* tmp_vals = nullptr;
  int* cand = nullptr;
  float *unary = nullptr, *hproj = nullptr, *lattice = nullptr, *qrows = nullptr;
  int *path = nullptr, *out_tokens = nullptr;
  __half* exl3_xh = nullptr;
  size_t exl3_xh_cap_halves = 0;
  float* exl3_partial = nullptr;
  size_t exl3_partial_cap_floats = 0;
  unsigned* exl3_done = nullptr;
  size_t exl3_done_cap = 0;
  MuseDFlashBatchMeta8* meta_dev = nullptr;
  std::array<int, kDFlashMaxBlock * kMaxSlotBatch> host_tokens{};

  MuseDFlashDeviceWorkspace(const MuseGlimmerDFlashGeometry& g, int commit_rows = 128, int batch = 1)
      : geom(g), max_commit_rows(commit_rows), max_batch(batch) {
    if (!g.IsValid() || commit_rows < 1 || batch < 1 || batch > kMaxSlotBatch) {
      throw std::invalid_argument("muse_glimmer dflash: invalid workspace parameters");
    }
    logits_stride_cap = CheckedIntSize(CheckedAlignUp(size_t(g.vocab), 128u));
    const size_t B = size_t(batch);
    const size_t Bk = CheckedMulBytes(size_t(g.block_size), B);
    const size_t P = CheckedMulBytes(size_t(g.Proposals()), B);
    const size_t D = size_t(g.hidden), I = size_t(g.intermediate), K = size_t(g.selector_top_k);
    const size_t C = size_t(commit_rows);
    const size_t F = size_t(g.FeatureWidth());
    const size_t batch_commit = CheckedMulBytes(size_t(kDFlashMaxBlock), size_t(kMaxSlotBatch));
    exl3_xh_cap_halves = std::max({CheckedMulBytes(C, F), CheckedMul3(3, Bk, D), CheckedMulBytes(Bk, I)});
    const size_t df_qkv = CheckedAddBytes(size_t(g.QDim()), CheckedMulBytes(2, size_t(g.KvDim())));
    const size_t two_i = CheckedMulBytes(2, I);
    const size_t df_max_o = std::max({df_qkv, two_i, D});
    exl3_partial_cap_floats = std::max({
        CheckedMul3(32, 10, D),
        CheckedMul3(32, 2, two_i),
        CheckedMul3(32, 4, df_qkv),
    });
    exl3_done_cap = CheckedAlignUp(df_max_o, 128u) / 128u;

    const std::vector<size_t> f32 = {
        CheckedMulBytes(batch_commit, F),
        CheckedMulBytes(C, D),
        CheckedMulBytes(C, D),
        CheckedMulBytes(C, size_t(g.KvDim())),
        CheckedMulBytes(C, size_t(g.KvDim())),
        CheckedMulBytes(Bk, D),
        CheckedMulBytes(Bk, D),
        CheckedMulBytes(Bk, D),
        CheckedMulBytes(Bk, D),
        CheckedMulBytes(Bk, size_t(g.ConvProjOut())),
        CheckedMulBytes(Bk, size_t(g.ConvProjOut())),
        CheckedMulBytes(Bk, size_t(g.QDim())),
        CheckedMulBytes(Bk, size_t(g.KvDim())),
        CheckedMulBytes(Bk, size_t(g.KvDim())),
        CheckedMulBytes(Bk, size_t(g.QDim())),
        CheckedMulBytes(Bk, I),
        CheckedMulBytes(Bk, I),
        CheckedMulBytes(P, D),
        CheckedMulBytes(P, size_t(logits_stride_cap)),
        CheckedMul3(P, size_t(kDFlashTopKChunks), K),
        CheckedMulBytes(P, K),
        CheckedMulBytes(P, size_t(g.selector_rank)),
        CheckedMul3(P, K, K),
        CheckedMulBytes(P, K)};
    const std::vector<size_t> i32 = {
        Bk, CheckedMul3(P, size_t(kDFlashTopKChunks), K), CheckedMulBytes(P, K), P, P};

    size_t total = Align256(CheckedMulBytes(exl3_xh_cap_halves, sizeof(__half)));
    total = CheckedAddBytes(total, Align256(CheckedMulBytes(exl3_partial_cap_floats, sizeof(float))));
    total = CheckedAddBytes(total, Align256(CheckedMulBytes(exl3_done_cap, sizeof(unsigned))));
    total = CheckedAddBytes(total, Align256(sizeof(MuseDFlashBatchMeta8)));
    for (size_t n : f32) total = CheckedAddBytes(total, Align256(CheckedAddBytes(CheckedMulBytes(n, sizeof(float)), 16)));
    for (size_t n : i32) total = CheckedAddBytes(total, Align256(CheckedAddBytes(CheckedMulBytes(n, sizeof(int)), 16)));
    arena = DeviceArena(total);
    HIP_OK(hipMemset(arena.base, 0, arena.capacity));

    exl3_xh = reinterpret_cast<__half*>(arena.AllocBytes(CheckedMulBytes(exl3_xh_cap_halves, sizeof(__half))));
    exl3_partial = reinterpret_cast<float*>(arena.AllocBytes(CheckedMulBytes(exl3_partial_cap_floats, sizeof(float))));
    exl3_done = reinterpret_cast<unsigned*>(arena.AllocBytes(CheckedMulBytes(exl3_done_cap, sizeof(unsigned))));
    meta_dev = reinterpret_cast<MuseDFlashBatchMeta8*>(arena.AllocBytes(sizeof(MuseDFlashBatchMeta8)));
    size_t fi = 0;
    auto Fp = [&]() {
      return reinterpret_cast<float*>(arena.AllocBytes(CheckedAddBytes(CheckedMulBytes(f32[fi++], sizeof(float)), 16)));
    };
    size_t ii = 0;
    auto Ip = [&]() {
      return reinterpret_cast<int*>(arena.AllocBytes(CheckedAddBytes(CheckedMulBytes(i32[ii++], sizeof(int)), 16)));
    };
    ctx_taps = Fp(); ctx_proj = Fp(); ctx_hidden = Fp(); ctx_k = Fp(); ctx_v = Fp();
    res = Fp(); h = Fp(); y = Fp(); m = Fp(); cp = Fp(); mp = Fp();
    q = Fp(); kb = Fp(); vb = Fp(); att = Fp();
    gate = Fp(); up = Fp(); hid = Fp();
    logits = Fp(); tmp_vals = Fp();
    unary = Fp(); hproj = Fp(); lattice = Fp(); qrows = Fp();
    tokens = Ip(); tmp_ids = Ip(); cand = Ip(); path = Ip(); out_tokens = Ip();
  }
};

struct DFlashProposeOptions {
  float temperature = 0.0f;
  uint64_t seed = 0;
  int max_tokens = kDFlashMaxBlock - 1;
  std::vector<float>* q_rows = nullptr;
  std::vector<int>* cand_ids = nullptr;
};

struct DFlashBatchSlotReq {
  const MuseDFlashDeviceState* state = nullptr;
  int anchor_token = 0;
  int pos = 0;
  int max_tokens = kDFlashMaxBlock - 1;
  float temperature = 0.0f;
  uint64_t seed = 0;
};

struct DFlashBatchCommitReq {
  MuseDFlashDeviceState* state = nullptr;
  int src_row0 = 0;
  int count = 0;
  int pos0 = 0;
};

// Session-owned scratch. A text session allocates none. QKV, patch input, shuffled rows and
// the expanded MLP never overlap, so one buffer covers all four uses.
struct VisionWorkspace {
  VisionGeometry geom;
  int patches;
  DeviceArena arena;
  uint8_t* rgb = nullptr;
  VisionPatch* order = nullptr;
  float *x = nullptr, *norm = nullptr, *tmp = nullptr;
  size_t tmp_bytes = 0;

  VisionWorkspace(const VisionGeometry& v, int context, const std::function<void(size_t)>& check = {})
      : geom(v), patches(0) {
    if (context <= 0 || v.max_tokens <= 0 || v.hidden <= 0 || v.intermediate <= 0 ||
        v.patch_dim <= 0 || (v.patch_dim % 2) != 0 || v.projector <= 0 || v.text <= 0) {
      throw std::invalid_argument("muse_glimmer: invalid vision workspace geometry");
    }
    const size_t patch_count = CheckedMulBytes(4, size_t(std::min(context, v.max_tokens)));
    patches = CheckedIntSize(patch_count);
    const size_t wide = std::max({size_t(v.intermediate), CheckedMulBytes(3, size_t(v.hidden)),
                                  size_t(v.patch_dim), size_t(v.projector / 4)});
    const size_t residual = std::max({size_t(v.hidden), size_t(v.text / 4), size_t(v.projector / 4)});
    const size_t pixels = Align256(CheckedMulBytes(patch_count, size_t(v.patch_dim / 2)));
    const size_t indices = Align256(CheckedMulBytes(patch_count, sizeof(VisionPatch)));
    auto bytes = [&](size_t cols) { return Align256(CheckedMul3(patch_count, cols, sizeof(float))); };
    const size_t x_bytes = bytes(residual);
    const size_t norm_bytes = bytes(size_t(v.hidden));
    tmp_bytes = bytes(wide);
    const size_t total = CheckedAddBytes(CheckedAddBytes(pixels, indices),
                                         CheckedAddBytes(CheckedAddBytes(x_bytes, norm_bytes), tmp_bytes));
    if (check) check(total);
    arena = DeviceArena(total);
    rgb = arena.AllocBytes(pixels);
    order = reinterpret_cast<VisionPatch*>(arena.AllocBytes(indices));
    x = reinterpret_cast<float*>(arena.AllocBytes(x_bytes));
    norm = reinterpret_cast<float*>(arena.AllocBytes(norm_bytes));
    tmp = reinterpret_cast<float*>(arena.AllocBytes(tmp_bytes));
  }
};

}  // namespace crucible::muse_glimmer
