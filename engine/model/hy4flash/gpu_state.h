// SPDX-License-Identifier: Apache-2.0
// Physical slots retain their addresses across page relocation and graph replay.
#pragma once

#include <cmath>
#include <memory>
#include <span>
#include <vector>

#include "../../exl3/head_screen_api.h"
#include "../../gfx1151/common.h"
#include "arena_plan.h"
#include "hy4flash_tu_api.h"

namespace crucible::hy4flash {

struct Hy4StreamOwner {
  hipStream_t value = nullptr;
  Hy4StreamOwner() { HIP_OK(hipStreamCreateWithFlags(&value, hipStreamNonBlocking)); }
  ~Hy4StreamOwner() { if (value) HIP_OK_CLEANUP(hipStreamDestroy(value)); }
  Hy4StreamOwner(const Hy4StreamOwner&) = delete;
  Hy4StreamOwner& operator=(const Hy4StreamOwner&) = delete;
};

class Hy4Buffer {
 public:
  explicit Hy4Buffer(size_t bytes) : bytes_(bytes) {
    if (bytes) HIP_OK(hipMalloc(&base_, bytes));
  }
  ~Hy4Buffer() { if (base_) HIP_OK_CLEANUP(hipFree(base_)); }
  Hy4Buffer(const Hy4Buffer&) = delete;
  Hy4Buffer& operator=(const Hy4Buffer&) = delete;
  template<class T = uint8_t> T* At(size_t offset = 0, size_t count = 1) const {
    if (offset > bytes_ || count > (bytes_ - offset) / sizeof(T) || offset % alignof(T))
      throw std::logic_error("Hy4.1: invalid arena offset");
    return reinterpret_cast<T*>(base_ + offset);
  }
 private:
  uint8_t* base_ = nullptr;
  size_t bytes_;
};

using Hy4Wait = runtime::PassWait<runtime::StreamEvent>;

struct Hy4GpuSlot {
  Hy4Buffer data;
  Hy4DeviceSlot device;
  Hy4EngramHistory history;
  Hy4RotaryState rotary{};
  int pos = 0;

  Hy4GpuSlot(int physical, const Hy4ArenaPlan& p, Hy4Workspace w) : data(p.slot_bytes + p.rollback_bytes) {
    const auto& s = p.slot;
    device.swa = data.At<Hy4KvRow>(s.swa, kSwaLayers * kSwaWindow);
    device.tails = data.At<Hy4GroupTail>(s.tails, kSparseLayers);
    device.page_ids = data.At<int32_t>(s.page_ids, kHy4PageTableEntries);
    // The page table includes one overflow ID. Use only the following alignment padding.
    constexpr size_t table_bytes = kHy4PageTableEntries * sizeof(int32_t);
    static_assert(table_bytes + sizeof(int32_t) <= Hy4Align256(table_bytes));
    device.pos_dev = data.At<int32_t>(s.page_ids + table_bytes);
    device.rotary = reinterpret_cast<Hy4RotaryState*>(w.base + w.layout.rotary.offset) + physical;
    if (p.rollback_bytes) {
      device.rollback = data.At<Hy4VerifyRollbackSpec>(s.bytes);
      device.draft_indices = data.At<int32_t>(s.indices, kDflyLayers * kIdxTokens);
      device.draft_kv = data.At<Hy4KvRow>(s.draft_kv, kDflyLayers * kDflyMaxDraft);
      device.accepted_hidden = w.AcceptedHidden(physical);
      if (!device.accepted_hidden) throw std::logic_error("Hy4.1: missing physical draft state");
    }
  }
  void UploadPosition(hipStream_t stream) const {
    HIP_OK(hipMemcpyWithStream(const_cast<int32_t*>(device.pos_dev), &pos, sizeof(pos), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyWithStream(const_cast<Hy4RotaryState*>(device.rotary), &rotary, sizeof(rotary),
                               hipMemcpyHostToDevice, stream));
  }
  void Reset(hipStream_t stream) {
    pos = 0;
    history = {};
    rotary = {};
    // The coordinator has bound page IDs already. Clear only private recurrent state.
    HIP_OK(hipMemsetAsync(device.swa, 0, kSwaRingBytes + kGroupTailBytes, stream));
    if (device.draft_indices) {
      HIP_OK(hipMemsetAsync(device.draft_indices, 0xff, kDraftIndexBytes, stream));
      HIP_OK(hipMemsetAsync(device.accepted_hidden, 0, kHidden * sizeof(float), stream));
    }
  }
};

class Hy4Screen {
  static constexpr int blocks = kVocab / 128;
  static constexpr size_t groups = size_t(kHidden / kHeadScreenGroupSize) * kVocab;
  static constexpr size_t entries = kHeadScreenMaxRows * kHeadScreenMaxTopB;
  Hy4Buffer storage_;
  uint4* words_ = nullptr;
  __half* scales_ = nullptr;
  float *maxima_ = nullptr, *partial_ = nullptr, *rescored_ = nullptr;
  int* chosen_ = nullptr;
  unsigned* done_ = nullptr;
 public:
  float* saved = nullptr;
  Hy4Screen(size_t bytes, const Hy4DeviceLinear& head, hipStream_t stream) : storage_(bytes) {
    if (!bytes) return;
    size_t offset = 0;
    const auto take = [&]<typename T>(T*& ptr, size_t count) {
      ptr = storage_.At<T>(offset, count);
      offset += count * sizeof(T);
    };
    take(words_, groups);
    take(scales_, groups);
    take(maxima_, kHeadScreenMaxRows * blocks);
    take(chosen_, entries);
    take(rescored_, entries * 128);
    take(partial_, entries * kHeadScreenSplits * 128);
    take(done_, entries);
    take(saved, kHeadScreenMaxRows * kHidden);
    if (offset != bytes || !HeadScreenSupportsLinear(head.in_dim, head.logical_out, head.exl3_k, head.front_s))
      throw std::logic_error("Hy4.1: inconsistent head screen layout");
    CheckScales(head.in_scale, kHidden, stream);
    CheckScales(head.out_scale, kVocab, stream);
    HIP_OK(hipMemsetAsync(done_, 0, sizeof(unsigned) * entries, stream));
    LaunchBuildHeadScreenQ2(head.exl3_k, head.tiles, reinterpret_cast<const __half*>(head.out_scale),
                            kHidden, kVocab, head.front_s, words_, scales_, stream);
    HIP_OK(hipGetLastError());
  }
  void Score(const Hy4DeviceLinear& head, uint16_t* input, int rows, int top, hipStream_t stream) {
    auto* x = reinterpret_cast<__half*>(input);
    LaunchHeadScreenLinIn(saved, reinterpret_cast<const __half*>(head.in_scale), x, kHidden, rows, stream);
    LaunchHeadScreenQ2Coarse(kHidden, words_, scales_, x, rows, kVocab, maxima_, stream);
    LaunchHeadScreenSelectTopB(maxima_, blocks, top, rows, chosen_, stream);
    LaunchHeadScreenSparseRescore(head.exl3_k, kHidden, head.tiles, reinterpret_cast<const __half*>(head.out_scale),
                                  x, chosen_, top, rows, kVocab, partial_, done_, rescored_, stream);
  }
  void Read(std::span<float> logits, int rows, int top, hipStream_t stream) const {
    const size_t n = size_t(rows) * top;
    std::vector<int> ids(n);
    std::vector<float> values(n * 128);
    HIP_OK(hipMemcpyWithStream(ids.data(), chosen_, n * sizeof(int), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipMemcpyWithStream(values.data(), rescored_, values.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    std::fill(logits.begin(), logits.end(), -std::numeric_limits<float>::infinity());
    for (size_t i = 0; i < n; ++i) {
      if (unsigned(ids[i]) >= blocks) throw std::runtime_error("Hy4.1: invalid head block");
      std::copy_n(values.data() + i * 128, 128, logits.data() + (i / top) * kVocab + ids[i] * 128);
    }
  }
 private:
  static void CheckScales(const uint16_t* ptr, size_t count, hipStream_t stream) {
    std::vector<uint16_t> scales(count);
    HIP_OK(hipMemcpyWithStream(scales.data(), ptr, count * 2, hipMemcpyDeviceToHost, stream));
    for (const auto bits : scales)
      if ((bits & 0x7c00) == 0x7c00) throw std::domain_error("Hy4.1: nonfinite head scale");
  }
};

class Hy4GpuState {
  Hy4StreamOwner owner_;
  Hy4Buffer arena_, metadata_;
  std::vector<std::unique_ptr<Hy4GpuSlot>> slots_;
  size_t draft_capacity_;
 public:
  hipStream_t stream = owner_.value;
  Hy4Wait wait{stream};
  Hy4Workspace workspace;
  Hy4Screen screen;
  int32_t *tokens, *image_rows, *head_rows, *committed, *proposals;
  Hy4Axes* axes;
  float* confidence;

  Hy4GpuState(const Hy4ArenaPlan& p, int count, const Hy4DeviceLinear& head)
      : arena_(p.workspace.total_bytes),
        metadata_(p.workspace.rows * (sizeof(Hy4Axes) + 2 * sizeof(int32_t)) +
                  (p.workspace.output_rows + count + 2 * size_t(count) * kDflyMaxDraft) * sizeof(int32_t)),
        draft_capacity_(size_t(count) * kDflyMaxDraft),
        workspace{arena_.At(), p.workspace}, screen(p.screen_bytes, head, stream) {
    size_t off = 0;
    const auto ints = [&](size_t n) {
      auto* ptr = metadata_.At<int32_t>(off, n);
      off += n * sizeof(int32_t);
      return ptr;
    };
    tokens = ints(p.workspace.rows);
    image_rows = ints(p.workspace.rows);
    head_rows = ints(p.workspace.output_rows);
    committed = ints(count);
    proposals = ints(draft_capacity_);
    confidence = reinterpret_cast<float*>(ints(draft_capacity_));
    axes = metadata_.At<Hy4Axes>(off, p.workspace.rows);
    for (int i = 0; i < count; ++i) slots_.push_back(std::make_unique<Hy4GpuSlot>(i, p, workspace));
  }
  int Slots() const { return int(slots_.size()); }
  size_t DraftCapacity() const { return draft_capacity_; }
  Hy4GpuSlot& Slot(int physical) { return *slots_.at(physical); }
  template<class T = float> T* Ptr(const Hy4Region& region) const { return arena_.At<T>(region.offset); }
  Hy4LinearScratch Scratch() const {
    const auto& w = workspace.layout;
    return {Ptr<uint16_t>(w.linear_in), Ptr(w.linear_partial), w.linear_in.bytes,
            std::max(w.linear_partial.bytes, w.head_partial.bytes)};
  }
  void Upload(void* dst, const void* src, size_t bytes) {
    Hy4Wait::Pause pause(wait, stream);
    HIP_OK(hipMemcpyWithStream(dst, src, bytes, hipMemcpyHostToDevice, stream));
  }
  void Finish() {
    HIP_OK(hipGetLastError());
    wait.Sleep(stream);
    HIP_OK(hipStreamSynchronize(stream));
  }
};
}  // namespace crucible::hy4flash
