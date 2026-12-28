// Chunked dynamic GPU paged KV slab for Qwen4 (qwen4_moe / qwen4_exp).
// Allocates fixed-stride power-of-2 segments (default 256 pages, shift=8, zero udiv in kernels)
// on demand via hipMalloc and frees retired segments after active-page relocation + hipStreamSynchronize(0).
// Dedicated segment slot kQsaOverflowSegId (256) holds private per-slot speculative overflow pages.
#pragma once

#include "../gfx1151/common.h"
#include "../layers/cache_storage.h"
#include "qwen4_kv_pool.h"
#include "../model/flashnext/geometry.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

namespace crucible {

inline constexpr int kQsaTrunkLayers = kLayers / kQsaPeriod;

struct QsaSlabDeviceTables {
  const QsaPagedLayerSegs* layers[kQsaTrunkLayers];
};

// Copies `count` rows [src_slot..src_slot+count) from `src_gpu_page` to [dst_slot..dst_slot+count)
// in `dst_gpu_page` across all trunk QSA layers (K, V, and overlapping 4-token ik_pool blocks) in one launch.
__global__ void __launch_bounds__(256) QsaCopyKvPageRowsKernel(
    QsaSlabDeviceTables tables, int32_t dst_gpu_page, int dst_slot, int32_t src_gpu_page, int src_slot, int count,
    uint32_t k_pos_bytes, uint32_t v_pos_bytes, bool pool_bf16) {
  const int qi = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  if (qi >= kQsaTrunkLayers || r >= count) return;
  const QsaPagedLayerSegs* segs = tables.layers[qi];
  const uint32_t dseg = static_cast<uint32_t>(dst_gpu_page) >> kQsaSegShift;
  const uint32_t dloc = static_cast<uint32_t>(dst_gpu_page) & kQsaSegMask;
  const uint32_t sseg = static_cast<uint32_t>(src_gpu_page) >> kQsaSegShift;
  const uint32_t sloc = static_cast<uint32_t>(src_gpu_page) & kQsaSegMask;
  const int ds = dst_slot + r;
  const int ss = src_slot + r;

  if (t < static_cast<int>(k_pos_bytes / 4u)) {
    auto* dst_k = reinterpret_cast<uint32_t*>(segs->k[dseg] + (size_t(dloc) * 64 + size_t(ds)) * size_t(k_pos_bytes));
    const auto* src_k =
        reinterpret_cast<const uint32_t*>(segs->k[sseg] + (size_t(sloc) * 64 + size_t(ss)) * size_t(k_pos_bytes));
    dst_k[t] = src_k[t];
  }
  if (t < static_cast<int>(v_pos_bytes / 4u)) {
    auto* dst_v = reinterpret_cast<uint32_t*>(segs->v[dseg] + (size_t(dloc) * 64 + size_t(ds)) * size_t(v_pos_bytes));
    const auto* src_v =
        reinterpret_cast<const uint32_t*>(segs->v[sseg] + (size_t(sloc) * 64 + size_t(ss)) * size_t(v_pos_bytes));
    dst_v[t] = src_v[t];
  }
  if ((r & 3) == 0) {
    const int dblk = ds >> 2;
    const int sblk = ss >> 2;
    const size_t pool_page_bytes = pool_bf16 ? size_t(16) * size_t(kIdxDim) * 2u : size_t(16) * size_t(kIdxDim) * 4u;
    const int words = pool_bf16 ? (kIdxDim / 2) : kIdxDim;
    if (t < words) {
      auto* dst_p = reinterpret_cast<uint32_t*>(segs->pool[dseg] + size_t(dloc) * pool_page_bytes);
      const auto* src_p = reinterpret_cast<const uint32_t*>(segs->pool[sseg] + size_t(sloc) * pool_page_bytes);
      dst_p[t * 16 + dblk] = src_p[t * 16 + sblk];
    }
  }
}

// Packs (restore=false) or unpacks (restore=true) one full 64-token physical page across all trunk QSA layers
// between chunked GPU segments and a flat device staging buffer for async SSD spill and SHA-256 reload.
__global__ void __launch_bounds__(256) QsaSerializeKvPageKernel(
    QsaSlabDeviceTables tables, int32_t gpu_page, uint8_t* __restrict__ flat, bool restore,
    uint32_t k_pos_bytes, uint32_t v_pos_bytes, bool pool_bf16) {
  const int qi = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
  if (qi >= kQsaTrunkLayers || s >= 64) return;
  const QsaPagedLayerSegs* segs = tables.layers[qi];
  const uint32_t seg = static_cast<uint32_t>(gpu_page) >> kQsaSegShift;
  const uint32_t loc = static_cast<uint32_t>(gpu_page) & kQsaSegMask;
  const size_t k_page_bytes = size_t(64) * size_t(k_pos_bytes);
  const size_t v_page_bytes = size_t(64) * size_t(v_pos_bytes);
  const size_t pool_page_bytes = pool_bf16 ? size_t(16) * size_t(kIdxDim) * 2u : size_t(16) * size_t(kIdxDim) * 4u;
  const size_t layer_bytes = k_page_bytes + v_page_bytes + pool_page_bytes;
  uint8_t* layer_flat = flat + size_t(qi) * layer_bytes;

  if (t < static_cast<int>(k_pos_bytes / 4u)) {
    auto* slab_k = reinterpret_cast<uint32_t*>(segs->k[seg] + (size_t(loc) * 64 + size_t(s)) * size_t(k_pos_bytes));
    auto* flat_k = reinterpret_cast<uint32_t*>(layer_flat + size_t(s) * size_t(k_pos_bytes));
    if (restore) slab_k[t] = flat_k[t];
    else flat_k[t] = slab_k[t];
  }
  if (t < static_cast<int>(v_pos_bytes / 4u)) {
    auto* slab_v = reinterpret_cast<uint32_t*>(segs->v[seg] + (size_t(loc) * 64 + size_t(s)) * size_t(v_pos_bytes));
    auto* flat_v = reinterpret_cast<uint32_t*>(layer_flat + k_page_bytes + size_t(s) * size_t(v_pos_bytes));
    if (restore) slab_v[t] = flat_v[t];
    else flat_v[t] = slab_v[t];
  }
  if ((s & 3) == 0) {
    const int blk = s >> 2;
    const int words = pool_bf16 ? (kIdxDim / 2) : kIdxDim;
    if (t < words) {
      auto* slab_p = reinterpret_cast<uint32_t*>(segs->pool[seg] + size_t(loc) * pool_page_bytes);
      auto* flat_p = reinterpret_cast<uint32_t*>(layer_flat + k_page_bytes + v_page_bytes);
      const int idx = t * 16 + blk;
      if (restore) slab_p[idx] = flat_p[idx];
      else flat_p[idx] = slab_p[idx];
    }
  }
}

class QsaUnifiedKvSlab final : public QsaKvSlabBackend {
 public:
  using RecurrentHook = std::function<bool(int slot, uint8_t* host_buf, bool restore, size_t token_pos)>;
  using SlotCopyHook = std::function<bool(int dst_slot, int src_slot)>;
  // The state that the slot's last launch copied at its cut, as a checkpoint at `token_pos` (SaveRecurrentCut).
  using RecurrentCutHook = std::function<bool(int slot, uint8_t* host_buf, size_t token_pos)>;

  QsaUnifiedKvSlab(int kv_layout, bool pool_bf16, int max_context, RecurrentHook recurrent_hook,
                   SlotCopyHook slot_copy_hook = {}, RecurrentCutHook recurrent_cut_hook = {})
      : kv_layout_(kv_layout),
        pool_bf16_(pool_bf16),
        max_logical_pages_(static_cast<uint32_t>(KvPagePool::PagesForTokens(static_cast<size_t>(std::max(1, max_context)))) + 2u),
        k_pos_bytes_(static_cast<uint32_t>(KvqKPositionBytes(kv_layout))),
        v_pos_bytes_(static_cast<uint32_t>(KvqVPositionBytes(kv_layout))),
        k_page_bytes_(static_cast<size_t>(QsaPagedKPageBytes(kv_layout))),
        v_page_bytes_(static_cast<size_t>(QsaPagedVPageBytes(kv_layout))),
        pool_page_bytes_(static_cast<size_t>(QsaPagedPoolPageBytes(pool_bf16))),
        page_payload_bytes_(static_cast<size_t>(QsaPagedPagePayloadBytes(kQsaTrunkLayers, kv_layout, pool_bf16))),
        recurrent_hook_(std::move(recurrent_hook)),
        slot_copy_hook_(std::move(slot_copy_hook)),
        recurrent_cut_hook_(std::move(recurrent_cut_hook)) {}

  ~QsaUnifiedKvSlab() override { ReleaseAll(); }
  QsaUnifiedKvSlab(const QsaUnifiedKvSlab&) = delete;
  QsaUnifiedKvSlab& operator=(const QsaUnifiedKvSlab&) = delete;

  static int TrunkQsaIndex(int layer) noexcept {
    return (layer >= 0 && layer < kLayers && IsQsa(layer)) ? (layer / kQsaPeriod) : -1;
  }

  void ConfigureDynamic(uint32_t pages_per_seg, uint32_t initial_segs, uint32_t max_segs, int max_slots) override {
    if (pages_per_seg == 0 || pages_per_seg > kQsaPagesPerSegment || initial_segs < 1 || max_segs < initial_segs ||
        max_segs > kQsaMaxSegments || max_slots < 1 || max_slots > kMaxStreams) {
      throw std::invalid_argument("QsaUnifiedKvSlab invalid dynamic segment configuration");
    }
    ReleaseAll();
    pages_per_seg_ = pages_per_seg;
    max_segs_ = max_segs;
    max_slots_ = max_slots;
    configured_ = true;

    for (int qi = 0; qi < kQsaTrunkLayers; ++qi) {
      std::memset(&host_layer_segs_[qi], 0, sizeof(QsaPagedLayerSegs));
      HIP_OK(hipMalloc(&dev_layer_segs_[qi], sizeof(QsaPagedLayerSegs)));
      HIP_OK(hipMemset(dev_layer_segs_[qi], 0, sizeof(QsaPagedLayerSegs)));
    }
    for (int s = 0; s < max_slots_; ++s) {
      HIP_OK(hipMalloc(&dev_slot_page_ids_[s], size_t(max_logical_pages_) * sizeof(int32_t)));
      HIP_OK(hipMemset(dev_slot_page_ids_[s], 0, size_t(max_logical_pages_) * sizeof(int32_t)));
      host_slot_pages_[size_t(s)].reserve(max_logical_pages_);
    }

    // Dedicated private overflow segment in slot kQsaOverflowSegId (256): never moves or bloats pool segments.
    const size_t overflow_bytes = size_t(max_slots_) * page_payload_bytes_;
    HIP_OK(hipMalloc(&overflow_buf_, overflow_bytes));
    HIP_OK(hipMemset(overflow_buf_, 0, overflow_bytes));
    BindSegmentBuffer(kQsaOverflowSegId, overflow_buf_, size_t(max_slots_));

    HIP_OK(hipMalloc(&staging_buf_, page_payload_bytes_));

    for (uint32_t s = 0; s < initial_segs; ++s) {
      if (!TryAllocateKvSegment(s)) {
        ReleaseAll();
        throw std::runtime_error("QsaUnifiedKvSlab failed to allocate initial KV segment");
      }
    }
  }

  bool TryAllocateKvSegment(uint32_t seg_id) override {
    if (!configured_ || seg_id >= max_segs_ || seg_ptrs_[seg_id] != nullptr) return false;
    uint8_t* ptr = nullptr;
    const size_t bytes = size_t(pages_per_seg_) * page_payload_bytes_;
    const hipError_t err = hipMalloc(&ptr, bytes);
    if (err != hipSuccess || !ptr) {
      (void)hipGetLastError();  // Clear sticky OOM error so runtime stays healthy.
      return false;
    }
    seg_ptrs_[seg_id] = ptr;
    BindSegmentBuffer(seg_id, ptr, size_t(pages_per_seg_));
    ++allocated_segs_;
    return true;
  }

  void FreeKvSegment(uint32_t seg_id) override {
    if (!configured_ || seg_id >= max_segs_ || !seg_ptrs_[seg_id]) {
      throw std::invalid_argument("QsaUnifiedKvSlab invalid FreeKvSegment");
    }
    // Phase 2C H3: Synchronize GPU BEFORE clearing segment pointers and freeing memory.
    HIP_OK(hipStreamSynchronize(0));
    UnbindSegmentSlot(seg_id);
    HIP_OK_CLEANUP(hipFree(seg_ptrs_[seg_id]));
    seg_ptrs_[seg_id] = nullptr;
    --allocated_segs_;
  }

  void BindSlotPages(int slot, std::span<const int32_t> pool_page_ids, bool attach_overflow) override {
    if (slot < 0 || slot >= max_slots_) throw std::out_of_range("QsaUnifiedKvSlab slot out of range");
    const size_t count = pool_page_ids.size() + (attach_overflow ? 1u : 0u);
    if (count > max_logical_pages_) throw std::runtime_error("QsaUnifiedKvSlab page table exceeds max context");
    auto& host_pages = host_slot_pages_[size_t(slot)];
    host_pages.resize(count);
    for (size_t i = 0; i < pool_page_ids.size(); ++i) {
      host_pages[i] = EncodeGpuPageId(pool_page_ids[i]);
    }
    if (attach_overflow) {
      host_pages[pool_page_ids.size()] = OverflowGpuPageId(slot);
    }
    if (count > 0) {
      HIP_OK(hipMemcpyAsync(dev_slot_page_ids_[slot], host_pages.data(), count * sizeof(int32_t),
                            hipMemcpyHostToDevice, 0));
    }
  }

  void CopyPageRows(int32_t dst_pool_pid, int dst_slot, int32_t src_pool_pid, int src_slot, int count) override {
    if (count <= 0) return;
    QsaCopyKvPageRowsKernel<<<dim3(kQsaTrunkLayers, count), 256>>>(
        DeviceTables(), EncodeGpuPageId(dst_pool_pid), dst_slot, EncodeGpuPageId(src_pool_pid), src_slot, count,
        k_pos_bytes_, v_pos_bytes_, pool_bf16_);
    HIP_OK(hipGetLastError());
  }

  void CopyFromOverflow(int32_t dst_pool_pid, int slot, int count) override {
    if (count <= 0) return;
    QsaCopyKvPageRowsKernel<<<dim3(kQsaTrunkLayers, count), 256>>>(
        DeviceTables(), EncodeGpuPageId(dst_pool_pid), 0, OverflowGpuPageId(slot), 0, count,
        k_pos_bytes_, v_pos_bytes_, pool_bf16_);
    HIP_OK(hipGetLastError());
  }

  void ExtractKvPage(int32_t pool_pid, uint8_t* dst_host) override {
    QsaSerializeKvPageKernel<<<dim3(kQsaTrunkLayers, 64), 256>>>(
        DeviceTables(), EncodeGpuPageId(pool_pid), staging_buf_, /*restore=*/false,
        k_pos_bytes_, v_pos_bytes_, pool_bf16_);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(dst_host, staging_buf_, page_payload_bytes_, hipMemcpyDeviceToHost));
  }

  void RestoreKvPage(int32_t pool_pid, const uint8_t* src_host) override {
    HIP_OK(hipMemcpy(staging_buf_, src_host, page_payload_bytes_, hipMemcpyHostToDevice));
    QsaSerializeKvPageKernel<<<dim3(kQsaTrunkLayers, 64), 256>>>(
        DeviceTables(), EncodeGpuPageId(pool_pid), staging_buf_, /*restore=*/true,
        k_pos_bytes_, v_pos_bytes_, pool_bf16_);
    HIP_OK(hipGetLastError());
  }

  bool SupportsPendingCheckpointFold() const noexcept override { return bool(recurrent_hook_); }

  bool SaveRecurrentCheckpoint(int slot, uint8_t* dst_host) override {
    return SaveRecurrentCheckpointAtPos(slot, dst_host, 0);
  }

  bool SaveRecurrentCheckpointAtPos(int slot, uint8_t* dst_host, size_t token_pos) override {
    return recurrent_hook_ ? recurrent_hook_(slot, dst_host, /*restore=*/false, token_pos) : true;
  }

  bool SaveRecurrentCut(int slot, uint8_t* dst_host, size_t token_pos) override {
    return recurrent_cut_hook_ && recurrent_cut_hook_(slot, dst_host, token_pos);
  }

  void RestoreRecurrentCheckpoint(int slot, const uint8_t* src_host) override {
    if (recurrent_hook_) (void)recurrent_hook_(slot, const_cast<uint8_t*>(src_host), /*restore=*/true, 0);
  }

  bool CopyRecurrentState(int dst_slot, int src_slot) override {
    return slot_copy_hook_ && slot_copy_hook_(dst_slot, src_slot);
  }

  void Synchronize() override { HIP_OK(hipStreamSynchronize(0)); }

  const QsaPagedLayerSegs* LayerSegsPtr(int qsa_idx) const noexcept { return dev_layer_segs_.at(size_t(qsa_idx)); }
  const int32_t* SlotPageIdsPtr(int slot) const noexcept { return dev_slot_page_ids_.at(size_t(slot)); }
  // Only the flash stage can use these addresses. The index pool keeps its paged layout.
  std::pair<__half*, __half*> FlatPrefix(int slot, int layer, int end) const {
    const int qi = TrunkQsaIndex(layer);
    if (slot < 0 || slot >= max_slots_ || qi < 0 || kv_layout_ != kQsaKvLayoutFp16) return {};
    const auto& ids = host_slot_pages_[slot];
    if (!QsaFlatPrefix(ids, end)) return {};
    const uint32_t seg = uint32_t(ids.front()) >> kQsaSegShift;
    const size_t page = uint32_t(ids.front()) & kQsaSegMask;
    const auto& layer_segs = host_layer_segs_[qi];
    if (!layer_segs.k[seg] || !layer_segs.v[seg]) return {};
    return {reinterpret_cast<__half*>(layer_segs.k[seg] + page * k_page_bytes_),
            reinterpret_cast<__half*>(layer_segs.v[seg] + page * v_page_bytes_)};
  }
  size_t PagePayloadBytes() const noexcept { return page_payload_bytes_; }
  int KvLayout() const noexcept { return kv_layout_; }
  bool PoolBf16() const noexcept { return pool_bf16_; }

 private:
  int32_t EncodeGpuPageId(int32_t pool_pid) const noexcept {
    if (pages_per_seg_ == kQsaPagesPerSegment) return pool_pid;
    const uint32_t seg = static_cast<uint32_t>(pool_pid) / pages_per_seg_;
    const uint32_t loc = static_cast<uint32_t>(pool_pid) % pages_per_seg_;
    return static_cast<int32_t>((seg << kQsaSegShift) | loc);
  }

  static int32_t OverflowGpuPageId(int slot) noexcept {
    return static_cast<int32_t>((kQsaOverflowSegId << kQsaSegShift) | static_cast<uint32_t>(slot));
  }

  QsaSlabDeviceTables DeviceTables() const noexcept {
    QsaSlabDeviceTables t{};
    for (int qi = 0; qi < kQsaTrunkLayers; ++qi) t.layers[qi] = dev_layer_segs_[qi];
    return t;
  }

  void BindSegmentBuffer(uint32_t seg_slot, uint8_t* base, size_t seg_pages) {
    const size_t k_layer_bytes = seg_pages * k_page_bytes_;
    const size_t v_layer_bytes = seg_pages * v_page_bytes_;
    const size_t p_layer_bytes = seg_pages * pool_page_bytes_;
    size_t off = 0;
    for (int qi = 0; qi < kQsaTrunkLayers; ++qi) {
      host_layer_segs_[qi].k[seg_slot] = base + off;
      off += k_layer_bytes;
      host_layer_segs_[qi].v[seg_slot] = base + off;
      off += v_layer_bytes;
      host_layer_segs_[qi].pool[seg_slot] = base + off;
      off += p_layer_bytes;
      HIP_OK(hipMemcpy(dev_layer_segs_[qi], &host_layer_segs_[qi], sizeof(QsaPagedLayerSegs), hipMemcpyHostToDevice));
    }
  }

  void UnbindSegmentSlot(uint32_t seg_slot) {
    for (int qi = 0; qi < kQsaTrunkLayers; ++qi) {
      host_layer_segs_[qi].k[seg_slot] = nullptr;
      host_layer_segs_[qi].v[seg_slot] = nullptr;
      host_layer_segs_[qi].pool[seg_slot] = nullptr;
      HIP_OK(hipMemcpy(dev_layer_segs_[qi], &host_layer_segs_[qi], sizeof(QsaPagedLayerSegs), hipMemcpyHostToDevice));
    }
  }

  void ReleaseAll() noexcept {
    if (!configured_) return;
    for (uint32_t s = 0; s < kQsaMaxSegments; ++s) {
      if (seg_ptrs_[s]) {
        HIP_OK_CLEANUP(hipFree(seg_ptrs_[s]));
        seg_ptrs_[s] = nullptr;
      }
    }
    if (overflow_buf_) {
      HIP_OK_CLEANUP(hipFree(overflow_buf_));
      overflow_buf_ = nullptr;
    }
    if (staging_buf_) {
      HIP_OK_CLEANUP(hipFree(staging_buf_));
      staging_buf_ = nullptr;
    }
    for (auto*& p : dev_layer_segs_) {
      if (p) {
        HIP_OK_CLEANUP(hipFree(p));
        p = nullptr;
      }
    }
    for (auto*& p : dev_slot_page_ids_) {
      if (p) {
        HIP_OK_CLEANUP(hipFree(p));
        p = nullptr;
      }
    }
    // The host copies name the freed memory. Without slots, FlatPrefix and BindSlotPages refuse each call.
    host_layer_segs_.fill(QsaPagedLayerSegs{});
    for (auto& pages : host_slot_pages_) pages.clear();
    max_slots_ = 0;
    allocated_segs_ = 0;
    configured_ = false;
  }

  const int kv_layout_;
  const bool pool_bf16_;
  const uint32_t max_logical_pages_;
  const uint32_t k_pos_bytes_;
  const uint32_t v_pos_bytes_;
  const size_t k_page_bytes_;
  const size_t v_page_bytes_;
  const size_t pool_page_bytes_;
  const size_t page_payload_bytes_;
  RecurrentHook recurrent_hook_;
  SlotCopyHook slot_copy_hook_;
  RecurrentCutHook recurrent_cut_hook_;

  bool configured_ = false;
  uint32_t pages_per_seg_ = 0;
  uint32_t max_segs_ = 0;
  uint32_t allocated_segs_ = 0;
  int max_slots_ = 0;

  std::array<uint8_t*, kQsaMaxSegments> seg_ptrs_{};
  uint8_t* overflow_buf_ = nullptr;
  uint8_t* staging_buf_ = nullptr;
  std::array<QsaPagedLayerSegs, kQsaTrunkLayers> host_layer_segs_{};
  std::array<QsaPagedLayerSegs*, kQsaTrunkLayers> dev_layer_segs_{};
  std::array<int32_t*, kMaxStreams> dev_slot_page_ids_{};
  std::array<std::vector<int32_t>, kMaxStreams> host_slot_pages_{};
};

}  // namespace crucible
