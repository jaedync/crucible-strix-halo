// One model owner publishes batches. Workers fetch independent rows using
// pread on the same immutable table. No HIP call runs on a worker thread.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace crucible::engram {

inline constexpr char kDefaultPrefix[] = "";
enum class PassKind { kPrefill, kDecode, kVerify };
inline constexpr int kMinHintRows = 128, kAheadPerWorker = 32;
constexpr bool IssueHints(PassKind pass, int rows) {
  return pass == PassKind::kPrefill && rows >= kMinHintRows;
}

// Table owns the shard descriptors and must outlive Stop(). Each layer exposes head_dim.
// Capturing its concrete type keeps the hot lookup loop free of virtual calls.
template <class Buffer, int MaxWorkers = 8, const char* Prefix = kDefaultPrefix>
class EngramPrefetchPool {
 public:
  static_assert(MaxWorkers > 0 && MaxWorkers <= std::numeric_limits<int>::max() / kAheadPerWorker);
  static constexpr int kWorkers = MaxWorkers;
  static constexpr int kAhead = kAheadPerWorker * kWorkers;

  EngramPrefetchPool() = default;
  ~EngramPrefetchPool() { Stop(); }
  EngramPrefetchPool(const EngramPrefetchPool&) = delete;
  EngramPrefetchPool& operator=(const EngramPrefetchPool&) = delete;

  void Start(std::nullptr_t, int, int, int) { Stop(); }

  template <class Table>
  void Start(const Table* table, int layers, int cols, int width) {
    Stop();
    if (!table || !table->IsOpen() || layers <= 0 || cols <= 0) return;
    if (table->Layers().size() != static_cast<size_t>(layers) || width <= 0 ||
        !std::all_of(table->Layers().begin(), table->Layers().end(),
                     [width](const auto& layer) { return layer.head_dim == width; })) {
      throw std::invalid_argument(std::string(Prefix) + "Engram staging geometry differs from table");
    }
    slots_ = std::make_unique<Slot[]>(layers);
    layers_ = layers;
    cols_ = cols;
    width_ = width;
    generation_.store(0, std::memory_order_relaxed);
    try {
      for (int i = 0; i < std::min(kWorkers, cols); ++i) workers_.emplace_back([this, table] { Run(*table); });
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
    layers_ = 0;
    count_ = 0;
  }

  bool Active() const noexcept { return !workers_.empty(); }

  // The consumer must finish all DMA reads before publishing another batch.
  // A layer can be ready while workers still access its queue, so wait for
  // retirement as well as completion before reusing any storage.
  // The default preserves the original row-count policy. Batched verification
  // must pass kVerify because its combined row count can reach the hint limit.
  void EnqueuePass(std::vector<int64_t> hashes, int rows, PassKind pass = PassKind::kPrefill) {
    if (!Active() || rows <= 0 || rows > (std::numeric_limits<int>::max() - kWorkers) / cols_ ||
        hashes.size() != static_cast<size_t>(rows) * cols_ * layers_) {
      throw std::invalid_argument(std::string(Prefix) + "invalid Engram hash batch");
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
    issue_hints_ = IssueHints(pass, rows);
    count_ = count;
    pending_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);
    const auto last = generation_.load(std::memory_order_relaxed);
    Publish(last == kStop - 1 ? 1 : last + 1);
  }

  const float* WaitSlot(int i) const {
    if (i < 0 || i >= layers_ || !count_) throw std::out_of_range(std::string(Prefix) + "invalid Engram batch slot");
    const Slot& slot = slots_[i];
    WaitZero(slot.remaining);
    if (slot.error) std::rethrow_exception(slot.error);
    return reinterpret_cast<const float*>(slot.buf.ptr);
  }

  bool Pinned(int i) const { return i >= 0 && i < layers_ && slots_[i].buf.pinned; }
  void DrainAll() const noexcept { WaitZero(pending_); }

 private:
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

  template <class Table>
  void ReadLayer(const Table& table, int layer) noexcept {
    Slot& slot = slots_[layer];
    auto* out = reinterpret_cast<float*>(slot.buf.ptr);
    // Hint only known hashes in this prefill batch. AdviseRow skips cached
    // rows. Decode and DSpark verify issue no hints or expert predictions.
    bool ahead = issue_hints_;
    auto hash = [&](int item) {
      const size_t row = item / cols_;
      return hashes_[(row * layers_ + layer) * cols_ + item % cols_];
    };
    for (;;) {
      const int item = slot.next.fetch_add(1, std::memory_order_relaxed);
      if (item >= count_) break;
      try {
        if (ahead && item < count_ - kAhead) ahead = table.AdviseRow(layer, hash(item + kAhead));
        table.LookupSingleRow(layer, hash(item), out + static_cast<size_t>(item) * width_);
      } catch (...) {
        if (!slot.failed.test_and_set(std::memory_order_relaxed)) slot.error = std::current_exception();
      }
      Complete(slot.remaining);
    }
  }

  template <class Table>
  void Run(const Table& table) noexcept {
    uint32_t seen = 0;
    for (;;) {
      generation_.wait(seen, std::memory_order_acquire);
      seen = generation_.load(std::memory_order_acquire);
      if (seen == kStop) return;
      // Issue all earlier-layer reads before consuming queue depth for a later layer.
      for (int i = 0; i < layers_; ++i) ReadLayer(table, i);
      Complete(pending_);
    }
  }

  int layers_ = 0, cols_ = 0, width_ = 0, count_ = 0;
  bool issue_hints_ = false;
  std::unique_ptr<Slot[]> slots_;
  std::vector<int64_t> hashes_;
  std::vector<std::thread> workers_;
  alignas(64) std::atomic<uint32_t> generation_{0};
  alignas(64) std::atomic<int> pending_{0};
};

// On early return, retire pending DMA before a producer can resize the pinned buffers.
// Set pending before the first upload and clear it after the pass completion fence.
template <class Pool, class Fence>
class PrefetchDrainGuard {
 public:
  static_assert(std::is_nothrow_invocable_v<Fence&>);
  PrefetchDrainGuard(Pool* pool, Fence fence) : pool_(pool), fence_(std::move(fence)) {}
  PrefetchDrainGuard(const PrefetchDrainGuard&) = delete;
  PrefetchDrainGuard& operator=(const PrefetchDrainGuard&) = delete;
  ~PrefetchDrainGuard() {
    if (pending) fence_();
    if (pool_) pool_->DrainAll();
  }
  bool pending = false;

 private:
  Pool* pool_;
  Fence fence_;
};

}  // namespace crucible::engram
