// One model owner publishes batches. Workers fetch independent rows using
// pread on the same immutable table. No HIP call runs on a worker thread.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "engram_reader.h"

namespace crucible::deepseekv41 {

template <class Buffer>
class EngramPrefetchPool {
 public:
  EngramPrefetchPool() = default;
  ~EngramPrefetchPool() { Stop(); }
  EngramPrefetchPool(const EngramPrefetchPool&) = delete;
  EngramPrefetchPool& operator=(const EngramPrefetchPool&) = delete;

  void Start(const EngramSsdTable* table, int layers, int cols, int width) {
    Stop();
    if (!table || !table->IsOpen() || layers <= 0 || cols <= 0) return;
    if (table->Layers().size() != static_cast<size_t>(layers) || width <= 0 ||
        !std::all_of(table->Layers().begin(), table->Layers().end(),
                     [width](const auto& layer) { return layer.head_dim == width; })) {
      throw std::invalid_argument("deepseek_v41: Engram staging geometry differs from table");
    }
    table_ = table;
    layers_ = layers;
    cols_ = cols;
    width_ = width;
    slots_ = std::make_unique<Slot[]>(layers);
    generation_.store(0, std::memory_order_relaxed);
    try {
      for (int i = 0; i < std::min(kWorkers, cols); ++i) workers_.emplace_back([this] { Run(); });
    } catch (...) {
      Stop();
      throw;
    }
  }

  void Stop() noexcept {
    if (Active()) {
      DrainAll();
      Publish(kStop);
      for (auto& worker : workers_) worker.join();
      workers_.clear();
    }
    slots_.reset();
    table_ = nullptr;
    layers_ = 0;
    count_ = 0;
  }

  bool Active() const noexcept { return !workers_.empty(); }

  // The consumer must finish all DMA reads before publishing another batch.
  // A layer can be ready while workers still access its queue, so wait for
  // retirement as well as completion before reusing any storage.
  void EnqueuePass(std::vector<int64_t> hashes, int rows) {
    if (!Active() || rows <= 0 || rows > (std::numeric_limits<int>::max() - kWorkers) / cols_ ||
        hashes.size() != static_cast<size_t>(rows) * cols_ * layers_) {
      throw std::invalid_argument("deepseek_v41: invalid Engram hash batch");
    }
    DrainAll();
    count_ = 0;  // Resize can release the old buffer before it throws. Invalidate all slots first.
    const int count = rows * cols_;
    for (int i = 0; i < layers_; ++i) slots_[i].buf.Resize(static_cast<size_t>(count) * width_ * sizeof(float));
    hashes_ = std::move(hashes);
    for (int i = 0; i < layers_; ++i) {
      Slot& slot = slots_[i];
      slot.error = nullptr;
      slot.failed.clear(std::memory_order_relaxed);
      slot.next.store(0, std::memory_order_relaxed);
      slot.remaining.store(count, std::memory_order_relaxed);
    }
    count_ = count;
    pending_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);
    const auto last = generation_.load(std::memory_order_relaxed);
    Publish(last == kStop - 1 ? 1 : last + 1);
  }

  const float* WaitSlot(int i) const {
    if (i < 0 || i >= layers_ || !count_) throw std::out_of_range("deepseek_v41: invalid Engram batch slot");
    const Slot& slot = slots_[i];
    WaitZero(slot.remaining);
    if (slot.error) std::rethrow_exception(slot.error);
    return reinterpret_cast<const float*>(slot.buf.ptr);
  }

  bool Pinned(int i) const { return i >= 0 && i < layers_ && slots_[i].buf.pinned; }
  void DrainAll() const noexcept { WaitZero(pending_); }

 private:
  static constexpr int kWorkers = 8;
  static constexpr uint32_t kStop = UINT32_MAX;
  static_assert(std::atomic<int>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free);

  struct alignas(64) Slot {
    Buffer buf;
    std::atomic<int> next{0}, remaining{0};
    std::atomic_flag failed{};
    std::exception_ptr error;
  };

  void Publish(uint32_t generation) noexcept {
    // libstdc++ 16 checks the waiter count before it wakes workers. Order that load after the store.
    // With only release ordering, a worker can sleep on the old generation after this check.
    generation_.store(generation, std::memory_order_seq_cst);
    generation_.notify_all();
  }

  static void WaitZero(const std::atomic<int>& counter) noexcept {
    int left = counter.load(std::memory_order_acquire);
    while (left) {
      counter.wait(left, std::memory_order_acquire);
      left = counter.load(std::memory_order_acquire);
    }
  }

  // The final decrement publishes every preceding worker's writes through
  // the release sequence. Only the model owner can wait on this counter.
  static void Complete(std::atomic<int>& counter) noexcept {
    if (counter.fetch_sub(1, std::memory_order_acq_rel) == 1) counter.notify_one();
  }

  void ReadLayer(int layer) noexcept {
    Slot& slot = slots_[layer];
    auto* out = reinterpret_cast<float*>(slot.buf.ptr);
    // Hint only known hashes in this prefill batch. AdviseRow skips cached
    // rows. Decode and DSpark verify issue no hints or expert predictions.
    constexpr int kAhead = 32 * kWorkers;
    constexpr int kMinHintRows = 128;
    bool ahead = count_ / cols_ >= kMinHintRows;
    auto hash = [&](int item) {
      const size_t row = item / cols_;
      return hashes_[(row * layers_ + layer) * cols_ + item % cols_];
    };
    for (;;) {
      const int item = slot.next.fetch_add(1, std::memory_order_relaxed);
      if (item >= count_) break;
      if (ahead && item < count_ - kAhead) ahead = table_->AdviseRow(layer, hash(item + kAhead));
      try {
        table_->LookupSingleRow(layer, hash(item), out + static_cast<size_t>(item) * width_);
      } catch (...) {
        if (!slot.failed.test_and_set(std::memory_order_relaxed)) slot.error = std::current_exception();
      }
      Complete(slot.remaining);
    }
  }

  void Run() noexcept {
    uint32_t seen = 0;
    for (;;) {
      generation_.wait(seen, std::memory_order_acquire);
      seen = generation_.load(std::memory_order_acquire);
      if (seen == kStop) return;
      // Issue all L1 reads before consuming NVMe queue depth for L14.
      for (int i = 0; i < layers_; ++i) ReadLayer(i);
      Complete(pending_);
    }
  }

  const EngramSsdTable* table_ = nullptr;
  int layers_ = 0, cols_ = 0, width_ = 0, count_ = 0;
  std::unique_ptr<Slot[]> slots_;
  std::vector<int64_t> hashes_;
  std::vector<std::thread> workers_;
  alignas(64) std::atomic<uint32_t> generation_{0};
  alignas(64) std::atomic<int> pending_{0};
};

}  // namespace crucible::deepseekv41
