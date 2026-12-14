// The fixed-size part of one sequence's device state, in one list (gdn-ckpt). SequenceState::Spans,
// ConversationStateIO::Spans and SlotCheckpointIO::Spans visit it. SequenceState checks its total against
// FixedBytes() at construction, so a buffer added to the list or to the formula alone stops the engine at start.
// CPU-visible: tests/fixed_state_test.cpp.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "geometry.h"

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
}  // namespace crucible
