// A target pass writes one mapped row per input. The existing ID wait also
// fences these stores on the integrated GPU. Draft passes must not use them.
#pragma once
#include "confidence.h"
#include "../gfx1151/pinned_buffer.h"
#include "../gfx1151/limits.h"
#include "../model/flashnext/geometry.h"

namespace crucible {
class DeepConfReadout {
 public:
  DeepConfReadout() {
    HIP_OK(hipHostGetDevicePointer(reinterpret_cast<void**>(&device_), rows_.data(), 0));
  }

  DeepConfRow* Begin(int count) {
    if (count < 1 || count > kPackedRows) throw std::invalid_argument("invalid DeepConf row count");
    size_ = count;
    retry_ = 0;
    return device_;
  }
  DeepConfRow* BeginPrefill(int count) {
    auto* out = Begin(count);
    // A non-predicting span does not launch a head. Clear stale rows before the first mapped GPU write.
    std::fill_n(rows_.data(), count, DeepConfRow{});
    return out;
  }
  std::span<const DeepConfRow> Rows() { return {rows_.data(), size_t(size_)}; }
  uint32_t RetryMask() const { return retry_; }

  void RecordGreedy(ConfidenceTracker& trace, int row, bool allow_stop = true) {
    if (row < 0 || row >= size_) throw std::out_of_range("invalid DeepConf row");
    const auto& score = rows_.data()[row];
    // A retry can change the global maximum, not the screened token already drawn.
    const float raw = retry_ & (1u << row) ? screened_peak_[row] : score.max_logit;
    trace.RecordDeviceRow(score, raw, allow_stop);
  }

  // Mixed routing splits a batch into several complete head passes. Carry
  // the retry bit and the original greedy logit with each reordered row.
  struct SavedRow { DeepConfRow score; float raw; bool retried; };

  void Save(std::span<SavedRow> out, size_t first, size_t dst, size_t count) {
    if (first > Rows().size() || count > Rows().size() - first || dst > out.size() || count > out.size() - dst)
      throw std::out_of_range("invalid DeepConf row range");
    for (size_t i = 0; i < count; ++i) {
      const size_t r = first + i;
      const bool retry = retry_ & (1u << r);
      out[dst + i] = {Rows()[r], retry ? screened_peak_[r] : Rows()[r].max_logit, retry};
    }
  }

  void Restore(std::span<const SavedRow> in) {
    Begin(int(in.size()));
    for (int r = 0; r < size_; ++r) {
      rows_.data()[r] = in[r].score;
      screened_peak_[r] = in[r].raw;
      if (in[r].retried) retry_ |= 1u << r;
    }
  }

  template <class Materialize>
  void Resolve(std::span<int> ids, float* logits, float* partial, hipStream_t stream, Materialize materialize) {
    if (ids.size() != size_t(size_)) throw std::invalid_argument("DeepConf ID count mismatch");
    for (int r = 0; r < size_; ++r) {
      if (!deepconf::Fallback(ids[r])) continue;
      ids[r] &= ~deepconf::kRetry;
      retry_ |= 1u << r;
      screened_peak_[r] = rows_.data()[r].max_logit;
    }
    if (!retry_) return;
    // Projection plans span the entire pass. Reduce only the affected ranges,
    // without replacing the sampler's IDs or its sparse packet source.
    materialize();
    for (int r = 0; r < size_;) {
      if (!(retry_ & (1u << r))) { ++r; continue; }
      const int first = r;
      while (r < size_ && (retry_ & (1u << r))) ++r;
      deepconf::Launch(logits + size_t(first) * kVocab, kVocab, r - first,
                       reinterpret_cast<deepconf::TileSummary*>(partial), device_ + first, nullptr, stream);
    }
    HIP_OK(hipGetLastError());
    HIP_OK(hipStreamSynchronize(stream));
  }

 private:
  static_assert(kPackedRows <= 32);
  PinnedBuffer<DeepConfRow, kPackedRows> rows_;
  DeepConfRow* device_ = nullptr;
  int size_ = 0;
  uint32_t retry_ = 0;
  float screened_peak_[kPackedRows];
};
}  // namespace crucible
