#pragma once

#include "../gfx1151/fixed_read.h"
#if defined(__HIPCC__)
#include "../gfx1151/registered_arena.h"
#endif
#include "state_private_dir.h"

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
      if (lock_ && owner_.disabled_) {
        owner_.ring_.Reset();
        owner_.arena_.Reset();
      }
    }
    std::span<uint8_t> Bytes() const noexcept { return data_; }
    bool ReadFixed(int fd) {
      if (lock_) {
        const StateFd direct(uma::OpenDirect(fd));
        if (direct.Valid()) {
          const uma::ReadRange range{0, 0, data_.size()};
          const int error = owner_.ring_.Read(direct.Get(), {&range, 1});
          if (!error) {
            owner_.fixed.fetch_add(1, std::memory_order_relaxed);
            return true;
          }
          std::fprintf(stderr, "KV: fixed read failed (errno=%d). Retrying the checked file.\n", error);
          if (error == EINVAL || error == EFAULT || error == EOPNOTSUPP || !owner_.ring_.Ready())
            owner_.disabled_ = true;
        } else {
          owner_.disabled_ = true;
        }
      }
      owner_.buffered.fetch_add(1, std::memory_order_relaxed);
      return false;
    }

   private:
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
    if (arena_.Allocate(bytes) && ring_.Register(arena_.Data(), arena_.Size())) return true;
    arena_.Reset();
    disabled_ = true;
    return false;
  }
  std::mutex mu_;
  bool disabled_ = false;
#if defined(__HIPCC__)
  uma::RegisteredArena arena_;
#else
  uma::LockedArena arena_;
#endif
  uma::FixedReadRing ring_;
};
}  // namespace crucible::nemochonk
