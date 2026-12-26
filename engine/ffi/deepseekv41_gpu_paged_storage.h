// GPU storage for the DeepSeek-V4.1 unified paged KV pool: binds Dsv41PagedKvManager to the device segment
// slab and the paged per-slot device states. Page rows move with hipMemcpyAsync; the O(1) turn checkpoint
// holds the window rings, the DSpark windows, the compressor groups and the Engram n-gram tail.
#pragma once

#if defined(__HIPCC__)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include "../model/deepseekv41/gpu_state.h"
#include "deepseekv41_paged_kv.h"

namespace crucible::ffi::deepseekv41 {

class Dsv41GpuPagedStorage final : public Dsv41PagedStorage {
 public:
  Dsv41GpuPagedStorage(const dsv::DeepseekV41Config& cfg, dsv::Dsv41UnifiedKvSlab& slab, int max_slots,
                       hipStream_t stream)
      : slab_(slab), stream_(stream), slots_(size_t(std::max(0, max_slots)), nullptr),
        bound_(size_t(std::max(0, max_slots))), pending_tail_(size_t(std::max(0, max_slots))) {
    (void)cfg;
    if (max_slots <= 0 || max_slots > slab.max_slots) {
      throw std::invalid_argument("deepseekv41 gpu paged storage: slot count exceeds the slab overflow pages");
    }
  }

  // The state must come from InitPaged(cfg, ..., slab.device, Dsv41OverflowGpuPageId(slot_idx), ...).
  void AttachSlot(int slot_idx, dsv::Dsv41DeviceState* st) {
    if (!ValidSlot(slot_idx)) throw std::out_of_range("deepseekv41 gpu paged storage: bad slot");
    if (st && (!st->paged || st->d_seg_tables != slab_.device)) {
      throw std::invalid_argument("deepseekv41 gpu paged storage: state is not paged on this slab");
    }
    if (st && (TurnCheckpointBytes(*st) != slab_.geom.checkpoint_bytes ||
               TurnCheckpointBytes(*st, false) != slab_.geom.encoder_checkpoint_bytes)) {
      throw std::invalid_argument("deepseekv41 gpu paged storage: state does not match the pool checkpoint layout");
    }
    slots_[size_t(slot_idx)] = st;
    bound_[size_t(slot_idx)].clear();
  }

  // After OpenSequence restored a checkpoint at matched tokens: set the device position and the Engram tail.
  void FinishRestore(int slot_idx, size_t matched, bool mtp_valid, bool decoder) {
    auto& st = State(slot_idx);
    const auto& tail = pending_tail_[size_t(slot_idx)];
    dsv::EngramHashState::History h(matched, dsv::EngramHashState::kDead);
    const size_t n = std::min(matched, tail.size());
    std::copy(tail.end() - std::ptrdiff_t(n), tail.end(), h.end() - std::ptrdiff_t(n));
    st.engram_hash.RestoreCache(h);
    st.pos = int(matched);
    st.mtp_pos = mtp_valid ? int(matched) : 0;
    st.pending_decoder_begin = 0;
    st.decoder_window_valid = decoder;
  }

  bool TryAllocateSegment(uint32_t seg_id) override { return slab_.TryAllocateSegment(seg_id); }
  void FreeSegment(uint32_t seg_id) override { slab_.FreeSegment(seg_id); }
  void Synchronize() override { HIP_OK(hipStreamSynchronize(stream_)); }

  void BindSlotPages(int slot_idx, std::span<const int32_t> pool_pages) override {
    if (!ValidSlot(slot_idx)) return;
    auto& gpu = bound_[size_t(slot_idx)];
    gpu.resize(pool_pages.size());
    for (size_t i = 0; i < pool_pages.size(); ++i) gpu[i] = Gpu(pool_pages[i]);
    if (auto* st = slots_[size_t(slot_idx)]) st->BindPageTable(gpu, dsv::Dsv41OverflowGpuPageId(slot_idx), stream_);
  }

  void CopyPageRows(int32_t dst_pool_pid, int dst_token, int32_t src_pool_pid, int src_token, int tokens) override {
    slab_.CopyTokens(Gpu(dst_pool_pid), dst_token, Gpu(src_pool_pid), src_token, tokens, stream_);
  }
  void CopyOverflowToPage(int slot_idx, int32_t dst_pool_pid, int tokens) override {
    slab_.CopyTokens(Gpu(dst_pool_pid), 0, dsv::Dsv41OverflowGpuPageId(slot_idx), 0, tokens, stream_);
  }
  void ExtractKvPage(int32_t pool_pid, uint8_t* dst_host) override { slab_.ExtractPage(Gpu(pool_pid), dst_host, stream_); }
  void RestoreKvPage(int32_t pool_pid, const uint8_t* src_host) override {
    slab_.RestorePage(Gpu(pool_pid), src_host, stream_);
  }

  void ExtractTurnCheckpoint(int slot_idx, uint8_t* dst_host, bool decoder) override {
    auto& st = State(slot_idx);
    size_t off = 0;
    ForEachFixedBuffer(st, decoder, [&](void* dev, size_t n) {
      HIP_OK(hipMemcpyWithStream(dst_host + off, dev, n, hipMemcpyDeviceToHost, stream_));
      off += n;
    });
    // The tail ends at the device position, even if the host cache still holds rejected draft tokens.
    const auto& cache = st.engram_hash.Cache();
    const size_t end = std::min(cache.size(), size_t(std::max(0, st.pos)));
    const size_t tail = size_t(slab_.geom.engram_tail_tokens);
    for (size_t i = 0; i < tail; ++i) {
      const size_t from_end = tail - i;
      const int32_t v = end >= from_end ? cache[end - from_end] : dsv::EngramHashState::kDead;
      std::memcpy(dst_host + off + i * sizeof(int32_t), &v, sizeof(int32_t));
    }
  }

  void RestoreTurnCheckpoint(int slot_idx, const uint8_t* src_host, bool decoder) override {
    auto& st = State(slot_idx);
    size_t off = 0;
    ForEachFixedBuffer(st, decoder, [&](void* dev, size_t n) {
      HIP_OK(hipMemcpyWithStream(dev, src_host + off, n, hipMemcpyHostToDevice, stream_));
      off += n;
    });
    auto& tail = pending_tail_[size_t(slot_idx)];
    tail.resize(size_t(slab_.geom.engram_tail_tokens));
    if (!tail.empty()) std::memcpy(tail.data(), src_host + off, tail.size() * sizeof(int32_t));
  }

  void TransferPartialTail(int slot_idx, int page_idx, int rem, uint8_t* host_buf, bool restore) override {
    if (!ValidSlot(slot_idx)) throw std::out_of_range("deepseekv41 gpu paged storage: bad slot");
    const auto& gpu = bound_[size_t(slot_idx)];
    if (page_idx < 0 || size_t(page_idx) >= gpu.size()) {
      throw std::out_of_range("deepseekv41 gpu paged storage: partial tail page is not bound");
    }
    slab_.TransferTail(gpu[size_t(page_idx)], rem, host_buf, restore, stream_);
  }

  // Exact checkpoint payload of a state: the same order as ForEachFixedBuffer plus the Engram tail.
  size_t TurnCheckpointBytes(dsv::Dsv41DeviceState& st, bool decoder = true) const {
    size_t total = 0;
    ForEachFixedBuffer(st, decoder, [&](void*, size_t n) { total += n; });
    return total + size_t(slab_.geom.engram_tail_tokens) * sizeof(int32_t);
  }

 private:
  bool ValidSlot(int slot_idx) const noexcept { return slot_idx >= 0 && size_t(slot_idx) < slots_.size(); }

  dsv::Dsv41DeviceState& State(int slot_idx) {
    if (!ValidSlot(slot_idx) || slots_[size_t(slot_idx)] == nullptr) {
      throw std::logic_error("deepseekv41 gpu paged storage: slot has no device state");
    }
    return *slots_[size_t(slot_idx)];
  }

  int32_t Gpu(int32_t pool_pid) const {
    const int32_t pid = dsv::EncodeDsv41GpuPageId(pool_pid, slab_.pages_per_segment);
    if (pid < 0) {
      throw std::out_of_range("deepseekv41 gpu paged storage: pool page has no device segment");
    }
    const uint32_t seg = uint32_t(pid) >> dsv::kDsv41KvSegShift;
    if (seg >= dsv::kDsv41KvMaxSegments || !slab_.HasSegment(seg)) {
      throw std::out_of_range("deepseekv41 gpu paged storage: pool page has no device segment");
    }
    return pid;
  }

  // Layer 20 produces global keys even before the decoder starts. Its local ring is still empty.
  template <class F>
  static void ForEachFixedBuffer(dsv::Dsv41DeviceState& st, bool decoder, F&& f) {
    const size_t win = size_t(st.sliding_window) * size_t(st.row_bytes.window_pos_bytes);
    const size_t encoder_layers = std::min(st.window_kv.size(), size_t(dsv::Dsv41PrefillPlan::kDecoder));
    const size_t layers = decoder ? st.window_kv.size() : encoder_layers;
    for (size_t i = 0; i < layers; ++i) f(st.window_kv[i], win);
    if (decoder) {
      for (auto* p : st.mtp_window_kv) f(p, win);
    }
    for (int s = 0; s < st.n_kv_sources; ++s) {
      const int r = st.kv_src_ratios[size_t(s)];
      if (r <= 1) continue;
      const size_t n = size_t(r) * size_t(st.head_dim) * sizeof(float);
      f(st.comp_kv_state[size_t(s)], n);
      f(st.comp_score_state[size_t(s)], n);
    }
  }

  dsv::Dsv41UnifiedKvSlab& slab_;
  hipStream_t stream_;
  std::vector<dsv::Dsv41DeviceState*> slots_;
  std::vector<std::vector<int32_t>> bound_;
  std::vector<std::vector<int32_t>> pending_tail_;
};

}  // namespace crucible::ffi::deepseekv41

#endif  // defined(__HIPCC__)
