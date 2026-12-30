// Packed device copy of the live rows of one Inkling 2 request: target KV, short-convolution rings, and the MTP or
// DFlash context. Copies only, so this header adds no kernel to the code object.
#pragma once

#include "dflash_device_state.h"
#include "gpu_arena.h"
#include "gpu_mtp_state.h"
#include "gpu_state.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace crucible::inkling2 {

// Matrices at one pitch, of which the first bytes are live. A slot with a ring shorter than the window has a context of
// that length, so a ring wraps only at the full window and row indices match between slots.
struct SnapshotBlock {
  uint8_t* live = nullptr;
  size_t pitch = 0, bytes = 0, count = 0;
};

inline std::vector<SnapshotBlock> LiveTargetBlocks(const Inkling2DeviceState& st) {
  const auto& g = st.geom;
  const size_t row = CheckedMul3(size_t(g.kv_heads), size_t(g.head_dim), KvElemBytes(st.kv_format));
  const int window = std::min(st.max_ctx, g.sliding_window);
  // The pool restores full pages separately. Only the sliding visits and convolution rings live in a paged checkpoint.
  const SnapshotBlock sliding{st.kv_arena.base, CheckedMulBytes(size_t(window), row),
                              CheckedMulBytes(size_t(std::min(st.pos, window)), row), 2 * size_t(g.TotalSlidingApps())};
  const SnapshotBlock conv{st.conv_arena.base, st.conv_pool_bytes, st.conv_pool_bytes, 1};
  if (st.page_table) return {sliding, conv};
  const SnapshotBlock full{st.kv_arena.base + CheckedMulBytes(sliding.pitch, sliding.count),
                           CheckedMulBytes(size_t(st.max_ctx), row), CheckedMulBytes(size_t(st.pos), row),
                           2 * size_t(g.TotalFullApps())};
  return {sliding, full, conv};
}

inline std::vector<SnapshotBlock> LiveMtpBlocks(const Inkling2MtpDeviceState& st) {
  const size_t row = CheckedMul3(size_t(st.geom.kv_heads), size_t(st.geom.head_dim), sizeof(float));
  std::vector<SnapshotBlock> blocks;
  for (const auto& slot : st.kv) {
    const size_t pitch = CheckedMulBytes(size_t(slot.capacity), row);
    const size_t bytes = CheckedMulBytes(size_t(std::min(st.pos, slot.capacity)), row);
    for (float* matrix : {slot.k, slot.v}) blocks.push_back({reinterpret_cast<uint8_t*>(matrix), pitch, bytes, 1});
  }
  const size_t feature = CheckedMulBytes(size_t(st.geom.hidden), sizeof(float));
  blocks.push_back({reinterpret_cast<uint8_t*>(st.f_rnn), feature, feature, 1});
  return blocks;
}

inline std::vector<SnapshotBlock> LiveDFlashBlocks(const Inkling2DFlashDeviceState& st) {
  const auto& g = st.geom;
  const size_t row = CheckedMulBytes(size_t(g.KvDim()), sizeof(uint16_t));
  const size_t pitch = CheckedMulBytes(size_t(g.sliding_window), row);
  const size_t bytes = CheckedMulBytes(size_t(std::min(st.end, g.sliding_window)), row);
  return {{reinterpret_cast<uint8_t*>(st.k), pitch, bytes, size_t(g.layers)},
          {reinterpret_cast<uint8_t*>(st.v), pitch, bytes, size_t(g.layers)}};
}

inline size_t PackedBytes(const std::vector<SnapshotBlock>& blocks) {
  size_t total = 0;
  for (const auto& b : blocks) total = CheckedAddBytes(total, Align256(CheckedMulBytes(b.bytes, b.count)));
  return total;
}

class Inkling2DeviceSnapshot {
 public:
  // The draft states that a request keeps. A DFlash ring that does not end at the target position is stale.
  struct Drafts {
    Inkling2MtpDeviceState* mtp = nullptr;
    Inkling2DFlashDeviceState* dflash = nullptr;

    int LiveRows(int pos) const {
      return mtp ? mtp->pos : dflash ? dflash->RowsAt(pos) : 0;
    }
  };

  static size_t Bytes(const Inkling2DeviceState& st, const Drafts& drafts) {
    return CheckedAddBytes(PackedBytes(LiveTargetBlocks(st)), PackedBytes(DraftBlocks(drafts, st.pos)));
  }

  // Waits for the copies. Nullopt: the device has no memory for the snapshot.
  static std::optional<Inkling2DeviceSnapshot> Save(const Inkling2DeviceState& st, const Drafts& drafts,
                                                    hipStream_t stream) {
    const auto target = LiveTargetBlocks(st);
    const auto draft = DraftBlocks(drafts, st.pos);
    const size_t bytes = CheckedAddBytes(PackedBytes(target), PackedBytes(draft));
    Inkling2DeviceSnapshot out;
    if (hipMalloc(&out.arena_.base, bytes) != hipSuccess) {
      out.arena_.base = nullptr;
      (void)hipGetLastError();  // Later launches read the sticky error.
      return std::nullopt;
    }
    out.arena_.capacity = bytes;
    out.pos_ = st.pos;
    out.paged_ = st.page_table != nullptr;
    out.draft_rows_ = drafts.LiveRows(st.pos);
    Copy(draft, Copy(target, out.arena_.base, false, stream), false, stream);
    HIP_OK(hipStreamSynchronize(stream));
    return out;
  }

  // Waits for the copies. A snapshot without draft rows leaves the drafts empty: MTP positions are relative and an empty
  // DFlash ring is valid, so the next pass warms both from there.
  void Restore(Inkling2DeviceState& st, const Drafts& drafts, hipStream_t stream) const {
    if (paged_ != (st.page_table != nullptr)) throw std::logic_error("inkling2: snapshot KV layout mismatch");
    if (st.pos != 0 || pos_ > st.max_ctx || drafts.LiveRows(0) != 0) {
      throw std::logic_error("inkling2: a snapshot needs an empty state with enough context");
    }
    st.pos = pos_;
    if (draft_rows_ > 0 && drafts.mtp) drafts.mtp->pos = draft_rows_;
    if (draft_rows_ > 0 && drafts.dflash) {
      drafts.dflash->end = pos_;
      drafts.dflash->valid = draft_rows_;
    }
    const auto target = LiveTargetBlocks(st);
    const auto draft = DraftBlocks(drafts, pos_);
    if (CheckedAddBytes(PackedBytes(target), PackedBytes(draft)) > arena_.capacity) {
      throw std::logic_error("inkling2: snapshot layout mismatch");
    }
    Copy(draft, Copy(target, arena_.base, true, stream), true, stream);
    HIP_OK(hipStreamSynchronize(stream));
  }

 private:
  static std::vector<SnapshotBlock> DraftBlocks(const Drafts& drafts, int pos) {
    if (drafts.LiveRows(pos) <= 0) return {};
    return drafts.mtp ? LiveMtpBlocks(*drafts.mtp) : LiveDFlashBlocks(*drafts.dflash);
  }

  // Returns the end of the packed blocks.
  static uint8_t* Copy(const std::vector<SnapshotBlock>& blocks, uint8_t* packed, bool restore, hipStream_t stream) {
    for (const auto& b : blocks) {
      const bool dense = b.pitch == b.bytes;
      const size_t bytes = dense ? b.bytes * b.count : b.bytes;
      for (size_t i = 0; bytes > 0 && i < (dense ? 1 : b.count); ++i) {
        uint8_t* live = b.live + i * b.pitch;
        uint8_t* saved = packed + i * b.bytes;
        HIP_OK(hipMemcpyAsync(restore ? live : saved, restore ? saved : live, bytes, hipMemcpyDeviceToDevice, stream));
      }
      packed += Align256(b.bytes * b.count);
    }
    return packed;
  }

  DeviceArena arena_;
  int pos_ = 0;
  bool paged_ = false;
  int draft_rows_ = 0;  // MTP: its position. DFlash: the valid rows that end at pos_.
};

}  // namespace crucible::inkling2
