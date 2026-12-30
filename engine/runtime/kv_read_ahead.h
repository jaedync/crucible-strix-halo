#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace crucible::nemochonk {

// Reads items 0..count-1 on a few threads and hands them to one consumer in order. At most `window` items are in
// memory: the item of the consumer and the items after it. An item that no thread could read is the consumer's to read,
// so every failure keeps one owner and one place in the order.
class KvReadAhead {
 public:
  struct Limits {
    size_t threads = 0;
    size_t window = 0;
  };
  // Reads one item into `out` on a thread. It has no side effect that the consumer can see. false: not read.
  using ReadItem = std::function<bool(size_t item, std::span<uint8_t> out)>;

  static constexpr size_t kAlign = 4096;  // of the bytes of an item, for direct reads
  static constexpr size_t kMaxThreads = 8;
  static constexpr size_t kWindowBytes = size_t(32) << 20;

  static Limits LimitsFor(size_t count, size_t item_bytes, size_t cpus = std::thread::hardware_concurrency()) {
    if (count < 2 || !item_bytes) return {};
    const size_t window = std::min(count, std::clamp<size_t>(kWindowBytes / item_bytes, 2, 2 * kMaxThreads));
    return {std::min({kMaxThreads, std::max<size_t>(cpus / 2, 1), window - 1}), window};
  }

  KvReadAhead(size_t count, size_t item_bytes, Limits limits, ReadItem read)
      : count_(count), item_bytes_(item_bytes), read_(std::move(read)), slots_(limits.window) {
    if (slots_.size() < 2) return;
    threads_.reserve(limits.threads);
    try {
      while (threads_.size() < limits.threads) threads_.emplace_back([this] { Work(); });
    } catch (const std::exception& error) {
      // No thread or no memory (std::system_error, std::bad_alloc). The exception must not leave: a member that holds a
      // running thread would end the process. The threads that started do the work, and the consumer reads the rest.
      std::fprintf(stderr, "KV: page read-ahead runs on %zu of %zu threads (%s).\n", threads_.size(), limits.threads,
                   error.what());
    }
  }
  ~KvReadAhead() {
    {
      std::lock_guard lock(mu_);
      stop_ = true;
    }
    work_.notify_all();
    for (std::thread& thread : threads_) thread.join();
  }
  KvReadAhead(const KvReadAhead&) = delete;
  KvReadAhead& operator=(const KvReadAhead&) = delete;

  // The bytes of the next item, valid until the next call. Null: the consumer reads this item itself.
  const uint8_t* Next() {
    std::unique_lock lock(mu_);
    const size_t item = head_++;
    if (threads_.empty() || item >= count_) return nullptr;
    work_.notify_all();  // the slot of the item before this one is free
    if (claimed_ <= item) {
      claimed_ = item + 1;
      return nullptr;
    }
    Slot& slot = slots_[item % slots_.size()];
    done_.wait(lock, [&] { return slot.state != State::Reading; });
    return slot.state == State::Read ? slot.bytes.get() : nullptr;
  }

  size_t ThreadsForTest() const noexcept { return threads_.size(); }

 private:
  enum class State { Reading, Read, NotRead };
  struct FreeAligned {
    void operator()(uint8_t* bytes) const noexcept { ::operator delete[](bytes, std::align_val_t{kAlign}); }
  };
  struct Slot {
    State state = State::NotRead;
    std::unique_ptr<uint8_t[], FreeAligned> bytes;
  };

  // Before the first Next() the window starts at item 0. After it, the item of the consumer keeps its slot.
  size_t LimitLocked() const { return std::min(count_, (head_ ? head_ - 1 : 0) + slots_.size()); }

  void Work() {
    std::unique_lock lock(mu_);
    for (;;) {
      work_.wait(lock, [&] { return stop_ || claimed_ == count_ || claimed_ < LimitLocked(); });
      if (stop_ || claimed_ == count_) return;
      const size_t item = claimed_++;
      Slot& slot = slots_[item % slots_.size()];
      slot.state = State::Reading;
      lock.unlock();
      const bool read = ReadInto(slot, item);
      lock.lock();
      slot.state = read ? State::Read : State::NotRead;
      done_.notify_one();
    }
  }

  // An exception here has no caller. The consumer reads the item again and gets the same error on its own thread.
  bool ReadInto(Slot& slot, size_t item) noexcept {
    try {
      if (!slot.bytes) slot.bytes.reset(new (std::align_val_t{kAlign}) uint8_t[item_bytes_]);
      return read_(item, {slot.bytes.get(), item_bytes_});
    } catch (...) {
      return false;
    }
  }

  const size_t count_;
  const size_t item_bytes_;
  const ReadItem read_;
  std::mutex mu_;
  std::condition_variable work_, done_;
  std::vector<Slot> slots_;  // an item uses slot item % size
  size_t claimed_ = 0;       // items below it have a reader
  size_t head_ = 0;          // calls of Next()
  bool stop_ = false;
  std::vector<std::thread> threads_;
};

}  // namespace crucible::nemochonk
