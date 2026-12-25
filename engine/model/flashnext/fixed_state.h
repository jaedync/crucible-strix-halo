// The fixed-size part of one sequence's device state, in one list (gdn-ckpt). SequenceState::Spans,
// ConversationStateIO::Spans and SlotCheckpointIO::Spans visit it. SequenceState checks its total against
// FixedBytes() at construction, so a buffer added to the list or to the formula alone stops the engine at start.
// CPU-visible: tests/fixed_state_test.cpp.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "../../gfx1151/limits.h"
#include "../../layers/gdn_pend.h"
#include "geometry.h"

#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#define GDN_FOLD_X86_VECTOR 1
#endif

namespace crucible {
constexpr size_t kGdnStateBytes = sizeof(float) * (kGdnStateFloats + kGdnScaleFloats);
constexpr size_t kGdnHistBytes = sizeof(float) * 16 * kGdnQkvWidth;
constexpr size_t kPleRingBytes = sizeof(float) * 16 * kWide;
// Matches hipMalloc base alignment for vectorized float4/uint4 loads and SnapshotCopyKernel.
inline constexpr size_t kFixedStateSlabAlign = 256;

inline size_t AlignFixedStateOffset(size_t offset) {
  static_assert((kFixedStateSlabAlign & (kFixedStateSlabAlign - 1)) == 0);
  if (offset > SIZE_MAX - (kFixedStateSlabAlign - 1)) {
    throw std::overflow_error("fixed state slab offset overflow");
  }
  return (offset + (kFixedStateSlabAlign - 1)) & ~(kFixedStateSlabAlign - 1);
}

struct FixedStateLayerOffsets {
  int layer = 0;
  size_t gstate = 0;
  size_t ghist = 0;
  size_t gpend = 0;
};

struct FixedStateSlabPlan {
  std::vector<FixedStateLayerOffsets> layers;
  size_t ple_ring = 0;
  size_t pend_bytes = 0;
  size_t total_bytes = 0;
};

// Plans one 256-byte-aligned contiguous slab in VisitFixedState snapshot order:
// all gstate layers, all ghist layers, all gpend layers (each in ascending layer ID order), then ple_ring.
inline FixedStateSlabPlan PlanFixedStateSlab(std::vector<int> gdn_layers, size_t pend_bytes) {
  if (!gdn_layers.empty() && pend_bytes == 0) {
    throw std::invalid_argument("fixed state slab requires positive pend_bytes when GDN layers exist");
  }
  std::sort(gdn_layers.begin(), gdn_layers.end());
  for (size_t i = 1; i < gdn_layers.size(); ++i) {
    if (gdn_layers[i] == gdn_layers[i - 1]) {
      throw std::invalid_argument("fixed state slab received duplicate GDN layer ID");
    }
  }
  FixedStateSlabPlan plan;
  plan.pend_bytes = pend_bytes;
  plan.layers.resize(gdn_layers.size());
  size_t offset = 0;
  const auto take = [&](size_t bytes) -> size_t {
    const size_t aligned = AlignFixedStateOffset(offset);
    if (bytes > SIZE_MAX - aligned) {
      throw std::overflow_error("fixed state slab size overflow");
    }
    offset = aligned + bytes;
    return aligned;
  };
  for (size_t i = 0; i < gdn_layers.size(); ++i) {
    plan.layers[i].layer = gdn_layers[i];
    plan.layers[i].gstate = take(kGdnStateBytes);
  }
  for (size_t i = 0; i < gdn_layers.size(); ++i) {
    plan.layers[i].ghist = take(kGdnHistBytes);
  }
  for (size_t i = 0; i < gdn_layers.size(); ++i) {
    plan.layers[i].gpend = take(pend_bytes);
  }
  plan.ple_ring = take(kPleRingBytes);
  plan.total_bytes = AlignFixedStateOffset(offset);
  return plan;
}

template <class State>
void BindFixedStateSlab(State& state, uint8_t* base, const FixedStateSlabPlan& plan) {
  if (plan.total_bytes == 0) {
    state.ple_ring = nullptr;
    return;
  }
  if (!base) {
    throw std::invalid_argument("fixed state slab base pointer is null");
  }
  if ((reinterpret_cast<uintptr_t>(base) & (kFixedStateSlabAlign - 1)) != 0) {
    throw std::invalid_argument("fixed state slab base pointer is not 256-byte aligned");
  }
  for (const auto& entry : plan.layers) {
    state.gstate[entry.layer] = reinterpret_cast<float*>(base + entry.gstate);
    state.ghist[entry.layer] = reinterpret_cast<float*>(base + entry.ghist);
    state.gpend[entry.layer] = reinterpret_cast<float*>(base + entry.gpend);
  }
  state.ple_ring = reinterpret_cast<float*>(base + plan.ple_ring);
}

// Minimal RAII owner for one device or host fixed-state slab (releases once on failure or destruction).
struct ScopedFixedSlab {
  using ReleaseFn = void (*)(void*) noexcept;
  uint8_t* ptr = nullptr;
  size_t bytes = 0;
  ReleaseFn release = nullptr;

  ScopedFixedSlab() = default;
  ScopedFixedSlab(uint8_t* p, size_t n, ReleaseFn fn) noexcept : ptr(p), bytes(n), release(fn) {}
  ScopedFixedSlab(const ScopedFixedSlab&) = delete;
  ScopedFixedSlab& operator=(const ScopedFixedSlab&) = delete;
  ScopedFixedSlab(ScopedFixedSlab&& other) noexcept
      : ptr(other.ptr), bytes(other.bytes), release(other.release) {
    other.ptr = nullptr;
    other.bytes = 0;
    other.release = nullptr;
  }
  ScopedFixedSlab& operator=(ScopedFixedSlab&& other) noexcept {
    if (this != &other) {
      Release();
      ptr = other.ptr;
      bytes = other.bytes;
      release = other.release;
      other.ptr = nullptr;
      other.bytes = 0;
      other.release = nullptr;
    }
    return *this;
  }
  ~ScopedFixedSlab() { Release(); }

  void Release() noexcept {
    if (ptr && release) release(ptr);
    ptr = nullptr;
    bytes = 0;
    release = nullptr;
  }
};

// In snapshot order: GDN states, conv rings, pending GDN rows, then the PLE ring. `pend_bytes` is one layer's
// pending-row buffer (kPend lives in a device header).
template <class State, class Add>
void VisitFixedState(const State& state, size_t pend_bytes, Add&& add) {
  for (const auto& [layer, pointer] : state.gstate) add(pointer, kGdnStateBytes);
  for (const auto& [layer, pointer] : state.ghist) add(pointer, kGdnHistBytes);
  for (const auto& [layer, pointer] : state.gpend) add(pointer, pend_bytes);
  add(state.ple_ring, kPleRingBytes);
}

template <class State>
size_t FixedStateBytes(const State& state, size_t pend_bytes) {
  size_t bytes = 0;
  VisitFixedState(state, pend_bytes, [&](const void*, size_t size) { bytes += size; });
  return bytes;
}

template <class State>
bool FixedStateMatches(const State& state, size_t pend_bytes, size_t expected) {
  return FixedStateBytes(state, pend_bytes) == expected;
}

// Floats per pending GDN row: normalized k[kGdnDim], conv v[kGdnDim], decay, beta (matches ops.h kPend).
inline constexpr int kGdnPendFloats = 2 * kGdnDim + 2;

inline float RoundBf16RneHost(float x) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    u = (u & 0xffff0000u) | 0x00400000u;
  } else {
    const uint32_t lsb = (u >> 16) & 1u;
    u = (u + 0x7fffu + lsb) & 0xffff0000u;
  }
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

// Validates whether an exact recurrent checkpoint at `token_pos` can be formed from live sequence
// state with retained fields {length, committed, window_start, pending} without mutating device state.
// Returns the number of pending GDN rows to fold (>= 0), or -1 if the state or 16-slot conv rings
// cannot represent `token_pos`.
inline int PendingGdnFoldRowsForCheckpoint(const std::array<size_t, 4>& retained_fields, size_t hist_size,
                                           size_t token_pos, int max_pend_rows,
                                           size_t page_tokens = 64u) noexcept {
  const size_t length = retained_fields[0];
  const size_t committed = retained_fields[1];
  const size_t window_start = retained_fields[2];
  const size_t pending = retained_fields[3];
  if (page_tokens == 0 || token_pos == 0 || (token_pos % page_tokens) != 0) return -1;
  if (hist_size != length || committed > length || window_start > committed) return -1;
  if (token_pos < committed || token_pos > length) return -1;
  const size_t fold_rows = token_pos - committed;
  if (fold_rows > pending || max_pend_rows < 0 || fold_rows > size_t(max_pend_rows)) return -1;
  const size_t commit_rows = committed - window_start;
  if (pending > SIZE_MAX - commit_rows) return -1;
  const size_t forward_rows = commit_rows + pending;
  if (forward_rows > SIZE_MAX - window_start) return -1;
  constexpr size_t kConvRingSlots = 16;
  // PLE uses a dilation-3 4-tap conv (src = p - 9 + 3*t) reading 9 prior rows (token_pos - 9 ..
  // token_pos - 1), so writing position >= token_pos + 7 overwrites slot (token_pos - 9) & 15.
  // PleMixSpanKernel holds rows >= kMaxRows (8) in ple_side_ until SettlePleSide commits up to length.
  constexpr size_t kPlePriorRows = 9;
  constexpr size_t kPleSafeTailRows = kConvRingSlots - kPlePriorRows;  // 7
  const size_t ple_written_end =
      forward_rows <= size_t(kMaxRows)
          ? (window_start + forward_rows)
          : std::max(window_start + size_t(kMaxRows), length);
  if (ple_written_end > token_pos && (ple_written_end - token_pos) > kPleSafeTailRows) return -1;
  // GDN ghist uses a dilation-1 4-tap conv reading 3 prior rows (token_pos - 3 .. token_pos - 1),
  // so writing position >= token_pos + 13 overwrites slot (token_pos - 3) & 15.
  // GdnSpan holds rows >= kGdnRingSafeRows (13) in gdn_side_ until SettlePleSide commits up to length.
  constexpr size_t kGdnPriorRows = 3;
  constexpr size_t kGdnSafeTailRows = kConvRingSlots - kGdnPriorRows;  // 13
  const size_t ghist_written_end =
      forward_rows <= kGdnSafeTailRows
          ? (window_start + forward_rows)
          : std::max(window_start + kGdnSafeTailRows, length);
  if (ghist_written_end > token_pos && (ghist_written_end - token_pos) > kGdnSafeTailRows) return -1;
  return static_cast<int>(fold_rows);
}

// Folds one pending row into the 128 x 128 state of one head: decay, the two half-column sums, the rank-1 update and
// the optional BF16 rounding. Both functions below inline this one body, so their results have the same bits.
[[gnu::always_inline]] inline void GdnFoldRowBody(float* state, const float* pe, bool round_bf16) noexcept {
  constexpr int kHalfDim = kGdnDim / 2;
  const float* const k = pe;
  const float* const v = pe + kGdnDim;
  const float decay = pe[2 * kGdnDim];
  const float beta = pe[2 * kGdnDim + 1];
  float part[2][kGdnDim] = {};
  for (int ii = 0; ii < kGdnDim; ++ii) {
    const float ki = k[ii];
    float* const sr = state + size_t(ii) * size_t(kGdnDim);
    float* const sum = part[ii / kHalfDim];
    for (int j = 0; j < kGdnDim; ++j) {
      const float s = sr[j] * decay;
      sr[j] = s;
      sum[j] = std::fmaf(s, ki, sum[j]);
    }
  }
  float delta[kGdnDim];
  for (int j = 0; j < kGdnDim; ++j) delta[j] = beta * (v[j] - (part[0][j] + part[1][j]));
  for (int ii = 0; ii < kGdnDim; ++ii) {
    const float ki = k[ii];
    float* const sr = state + size_t(ii) * size_t(kGdnDim);
    for (int j = 0; j < kGdnDim; ++j) sr[j] = std::fmaf(ki, delta[j], sr[j]);
    if (!round_bf16) continue;
    for (int j = 0; j < kGdnDim; ++j) sr[j] = RoundBf16RneHost(sr[j]);
  }
}

// Selects the host code for one folded row. The engine builds for plain x86-64, where each std::fmaf is a libm call:
// a fold of 7 rows then stops a decode step for 475 ms in place of 42 ms.
struct GdnHostFold {
  // Tests: off forces the plain path, so a test can compare both paths on one host.
  static bool& UseVector() { static bool use = true; return use; }
  static bool Vectorized() {
#ifdef GDN_FOLD_X86_VECTOR
    static const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return supported && UseVector();
#else
    return false;
#endif
  }
  static void PlainRow(float* state, const float* pe, bool round_bf16) noexcept {
    GdnFoldRowBody(state, pe, round_bf16);
  }
#ifdef GDN_FOLD_X86_VECTOR
  [[gnu::target("avx2,fma")]] static void VectorRow(float* state, const float* pe, bool round_bf16) noexcept {
    GdnFoldRowBody(state, pe, round_bf16);
  }
#endif
  using RowFn = void (*)(float*, const float*, bool) noexcept;
  static RowFn Row() {
#ifdef GDN_FOLD_X86_VECTOR
    if (Vectorized()) return &VectorRow;
#endif
    return &PlainRow;
  }
};

// Folds `fold_rows` pending GDN rows from gpend into gstate inside a host copy of the fixed-state slab.
// Matches GdnKernel (engine/layers/ops.h) half-column reduction order and optional per-row BF16 rounding
// without mutating live device state.
inline bool FoldFixedSlabPendingGdn(uint8_t* host_slab, size_t slab_bytes, const FixedStateSlabPlan& plan,
                                    int fold_rows, bool round_bf16_after_row) noexcept {
  if (fold_rows < 0 || !host_slab || plan.total_bytes > slab_bytes) return false;
  if (fold_rows == 0) return true;
  if ((reinterpret_cast<uintptr_t>(host_slab) % alignof(float)) != 0) return false;
  constexpr size_t kPendEntryBytes = size_t(kGdnPendFloats) * sizeof(float);
  const size_t max_pend_slot = SpanPendRow(kGdnHeads, kGdnHeads - 1, fold_rows - 1);
  if (max_pend_slot >= SIZE_MAX / kPendEntryBytes) return false;
  const size_t required_pend_bytes = (max_pend_slot + 1u) * kPendEntryBytes;
  if (required_pend_bytes > plan.pend_bytes) return false;

  const GdnHostFold::RowFn fold_row = GdnHostFold::Row();
  for (const auto& entry : plan.layers) {
    if ((entry.gstate % alignof(float)) != 0 || (entry.gpend % alignof(float)) != 0) return false;
    if (entry.gstate > slab_bytes || kGdnStateBytes > slab_bytes - entry.gstate) return false;
    if (entry.gpend > slab_bytes || plan.pend_bytes > slab_bytes - entry.gpend) return false;
    auto* const gstate_layer = reinterpret_cast<float*>(host_slab + entry.gstate);
    const auto* const gpend_layer = reinterpret_cast<const float*>(host_slab + entry.gpend);
    for (int h = 0; h < kGdnHeads; ++h) {
      float* const state = gstate_layer + size_t(h) * size_t(kGdnDim) * size_t(kGdnDim);
      for (int row = 0; row < fold_rows; ++row) {
        fold_row(state, gpend_layer + SpanPendRow(kGdnHeads, h, row) * size_t(kGdnPendFloats), round_bf16_after_row);
      }
    }
  }
  return true;
}

template <class State>
bool FoldSequenceSlabPendingGdn(uint8_t* host_buf, const State& state, size_t pend_bytes, int fold_rows,
                                bool round_bf16_after_row) {
  if (fold_rows <= 0) return fold_rows == 0;
  std::vector<int> gdn_layers;
  gdn_layers.reserve(state.gstate.size());
  for (const auto& [layer, _] : state.gstate) gdn_layers.push_back(layer);
  const FixedStateSlabPlan plan = PlanFixedStateSlab(std::move(gdn_layers), pend_bytes);
  return FoldFixedSlabPendingGdn(host_buf, state.FixedSlabBytes(), plan, fold_rows, round_bf16_after_row);
}
}  // namespace crucible
