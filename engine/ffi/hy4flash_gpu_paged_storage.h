// HIP transport for Hy4.1 Flash. The device table and each slot's page IDs
// keep fixed addresses even when the controller grows or retires a segment.
#pragma once

#ifdef __HIPCC__
#include "../model/hy4flash/gpu_state.h"
#include "hy4flash_paged_kv.h"

#include <array>
#include <memory>
#include <optional>
#include <utility>

namespace crucible::ffi::hy4flash {

class Hy4FlashGpuPagedStorage final : public Hy4FlashPagedStorage {
  struct Free {
    void operator()(uint8_t* p) const noexcept { HIP_OK_CLEANUP(hipFree(p)); }
  };

 public:
  Hy4FlashGpuPagedStorage(const Hy4FlashPagedKvOptions& opts, hipStream_t stream, h4::Hy4Wait* wait = nullptr)
      : Hy4FlashPagedStorage(opts), stream_(stream), wait_(wait), tables_(sizeof(h4::Hy4FlashKvSegTables)),
        staging_(Geom().page_payload_bytes) {
    InitTables(tables_.At<h4::Hy4FlashKvSegTables>(), staging_.At());
    if (!Allocate(h4::kHy4FlashKvOverflowSeg, opts.max_slots))
      throw std::runtime_error("Hy4.1: cannot allocate overflow KV pages");
    for (uint32_t id = 0; id < opts.initial_segments; ++id) {
      if (!TryAllocateSegment(id)) throw std::runtime_error("Hy4.1: cannot allocate initial KV segments");
    }
  }

  bool TryAllocateSegment(uint32_t id) override {
    return id < h4::kHy4FlashKvMaxSegments && !HasSegment(id) && Allocate(id, PagesPerSegment());
  }
  void FreeSegment(uint32_t id) override {
    if (id >= h4::kHy4FlashKvMaxSegments || !HasSegment(id)) return;
    SetSegment(id, nullptr);
    if (uint8_t* ptr = memory_[id].release()) HIP_OK_CLEANUP(hipFree(ptr));
  }
  void Synchronize() override { HIP_OK(hipStreamSynchronize(stream_)); }

 private:
  bool Allocate(uint32_t id, size_t pages) {
    const size_t size = Geom().SegmentAllocBytes(pages);
    uint8_t* base = nullptr;
    const auto status = hipMalloc(&base, size);
    if (status == hipErrorOutOfMemory) {
      (void)hipGetLastError();  // The controller can pause a peer instead of growing.
      return false;
    }
    HIP_OK(status);
    if (!base) return false;
    std::unique_ptr<uint8_t, Free> owned(base);
    HIP_OK(hipMemsetAsync(base, 0, size, stream_));
    SetSegment(id, base);
    memory_[id] = std::move(owned);
    return true;
  }

  // One pitched transfer per plane, not one launch per sparse source.
  void CopyPlane(void* dst, size_t dp, const void* src, size_t sp, size_t width) override {
    HIP_OK(hipMemcpy2DAsync(dst, dp, src, sp, width, h4::kSparseLayers, hipMemcpyDeviceToDevice, stream_));
  }
  void Transfer(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    std::optional<h4::Hy4Wait::Pause> pause;
    if (wait_ && wait_->Pending()) pause.emplace(*wait_, stream_);
    HIP_OK(hipMemcpyWithStream(dst, src, bytes, kind, stream_));
  }
  void Upload(void* dst, const void* src, size_t bytes) override { Transfer(dst, src, bytes, hipMemcpyHostToDevice); }
  void Download(void* dst, const void* src, size_t bytes) override { Transfer(dst, src, bytes, hipMemcpyDeviceToHost); }

  hipStream_t stream_;
  h4::Hy4Wait* wait_;
  h4::Hy4Buffer tables_, staging_;
  std::array<std::unique_ptr<uint8_t, Free>, h4::kHy4FlashKvTableSlots> memory_;
};

}  // namespace crucible::ffi::hy4flash
#endif
