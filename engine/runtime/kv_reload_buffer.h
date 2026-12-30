#pragma once

#include "../gfx1151/fixed_read.h"

#include <atomic>
#include <mutex>
#include <span>
#include <vector>

namespace crucible::nemochonk {
// Reuse one mapping per store. Only its owner may read into it, check the
// digest and publish the payload. Concurrent reloads keep private storage.
class KvReloadBuffer {
 public:
  class Lease {
   public:
    Lease(KvReloadBuffer& owner, size_t bytes) : owner_(owner), lock_(owner.mu_, std::try_to_lock) {
      if (lock_ && owner.Prepare(bytes)) {
        data_ = {owner.arena_.Data(), bytes};
      } else {
        if (lock_) lock_.unlock();
        fallback_.resize(bytes);
        data_ = fallback_;
      }
    }
    ~Lease() {
      // Release pinned pages after the consumer finishes even when a
      // filesystem rejects direct reads on the first restore.
      if (lock_ && (owner_.disabled_ || retire_)) {
        owner_.ring_.Reset();
        owner_.arena_.Reset();
      }
    }
    std::span<uint8_t> Bytes() const noexcept { return data_; }
    // Reload owns this open file description. Changing its flags cannot
    // affect a shard reader or a concurrent reload of a newer generation.
    bool ReadFixed(int fd) {
      if (lock_) {
        const int flags = ::fcntl(fd, F_GETFL);
        if (flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_DIRECT) == 0) {
          const uma::ReadRange range{0, 0, data_.size()};
          const int error = owner_.ring_.Read(fd, {&range, 1});
          if (!error) {
            owner_.fixed.fetch_add(1, std::memory_order_relaxed);
            return true;
          }
          if (owner_.ring_.LostCompletions() || ::fcntl(fd, F_SETFL, flags & ~O_DIRECT) != 0) {
            // Do not retry in memory that might still have an active writer.
            owner_.disabled_ = true;
            data_ = {};
            return false;
          }
          Fallback(error);
        } else {
          Fallback(errno);
        }
      }
      owner_.buffered.fetch_add(1, std::memory_order_relaxed);
      return false;
    }

   private:
    void Fallback(int error) {
      std::fprintf(stderr, "KV: O_DIRECT failed (errno=%d). Retrying the checked file.\n", error);
      if (error == EINVAL || error == EFAULT || error == EOPNOTSUPP || error == EACCES)
        owner_.disabled_ = true;
      // A partial submission can close the ring. Re-register on the next
      // restore instead of disabling the store after transient pressure.
      if (!owner_.ring_.Ready()) retire_ = true;
    }
    bool retire_ = false;
    KvReloadBuffer& owner_;
    std::unique_lock<std::mutex> lock_;
    std::vector<uint8_t> fallback_;
    std::span<uint8_t> data_;
  };
  std::atomic<uint64_t> fixed{0}, buffered{0};

 private:
  bool Prepare(size_t bytes) {
    // Never pin an arbitrarily large checkpoint. Small records do not pay
    // for an extra sector, descriptor and ring setup.
    constexpr size_t kMaxPinned = 16u << 20;
    if (disabled_ || bytes < uma::kBlock || bytes > kMaxPinned) return false;
    if (bytes <= arena_.Size()) return true;
    ring_.Reset();
    arena_.Reset();
    if (!arena_.Allocate(bytes)) {
      disabled_ = errno != ENOMEM && errno != EAGAIN;
      return false;
    }
    if (ring_.Register(arena_.Data(), arena_.Size())) return true;
    // A full file table or temporary memory pressure can clear between leases.
    disabled_ = errno != EMFILE && errno != ENFILE && errno != ENOMEM && errno != EAGAIN;
    arena_.Reset();
    return false;
  }
  std::mutex mu_;
  bool disabled_ = false;
  // The verifier and payload copy run on the CPU in both C++ and HIP builds.
  uma::LockedArena arena_;
  uma::FixedReadRing ring_;
};
}  // namespace crucible::nemochonk
