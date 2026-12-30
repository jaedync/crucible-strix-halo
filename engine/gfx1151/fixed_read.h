// A single issuer owns each ring. The engine ships without a liburing
// dependency, so use the stable Linux UAPI and require a shared SQ/CQ map.
#pragma once

#include "uma_arena.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <linux/time_types.h>
#include <poll.h>
#include <span>
#include <sys/uio.h>

namespace crucible::uma {
// Reopen the checked inode, not its original path. A dup would share file
// status flags and break concurrent unaligned reads of the same shard.
inline int OpenDirect(int fd) noexcept {
  char path[64];
  std::snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
  const int direct = ::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_DIRECT);
  if (direct < 0) {
    static std::atomic_flag warned{};
    if (!warned.test_and_set())
      std::fprintf(stderr, "UMA: O_DIRECT open failed (errno=%d). Using buffered reads.\n", errno);
  }
  return direct;
}

struct ReadRange {
  uint64_t offset;
  size_t dest;
  size_t bytes;  // The destination must also have space for the final sector.
};

class FixedReadRing {
 public:
  static constexpr unsigned kDepth = 16;
  FixedReadRing() = default;
  FixedReadRing(const FixedReadRing&) = delete;
  FixedReadRing& operator=(const FixedReadRing&) = delete;
  ~FixedReadRing() { Reset(); }

  // Linux caps each registered iovec at 1 GiB. Register the arena once,
  // not once per SHA worker, and split reads that cross an iovec boundary.
  bool Register(uint8_t* data, size_t bytes, size_t chunk = 1u << 30) noexcept {
    constexpr size_t kMaxBuffers = 256;
    if (lost_ || fd_ >= 0 || !data || !bytes || !chunk || chunk > (1u << 30) || chunk % kBlock ||
        bytes > chunk * kMaxBuffers || bytes % kBlock || reinterpret_cast<uintptr_t>(data) % kBlock) return false;
    params_ = {};
    fd_ = static_cast<int>(::syscall(SYS_io_uring_setup, kDepth, &params_));
    if (fd_ < 0) return Unavailable(errno);
    constexpr unsigned required = IORING_FEAT_SINGLE_MMAP | IORING_FEAT_EXT_ARG;
    if ((params_.features & required) != required) return Unavailable(ENOTSUP);
    const auto& sq = params_.sq_off;
    const auto& cq = params_.cq_off;
    map_bytes_ = std::max(sq.array + params_.sq_entries * sizeof(unsigned),
                          cq.cqes + params_.cq_entries * sizeof(io_uring_cqe));
    map_ = static_cast<uint8_t*>(::mmap(nullptr, map_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, IORING_OFF_SQ_RING));
    if (map_ == MAP_FAILED) return Unavailable(errno);
    sq_bytes_ = params_.sq_entries * sizeof(io_uring_sqe);
    sqes_ = static_cast<io_uring_sqe*>(::mmap(nullptr, sq_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, IORING_OFF_SQES));
    if (sqes_ == MAP_FAILED) return Unavailable(errno);
    std::array<iovec, kMaxBuffers> vec{};
    unsigned count = 0;
    for (size_t i = 0; i < bytes; i += chunk) vec[count++] = {data + i, std::min(chunk, bytes - i)};
    if (::syscall(SYS_io_uring_register, fd_, IORING_REGISTER_BUFFERS, vec.data(), count) < 0)
      return Unavailable(errno);
    data_ = data;
    size_ = bytes;
    chunk_ = chunk;
    return true;
  }

  bool Ready() const noexcept { return data_ != nullptr; }
  bool LostCompletions() const noexcept { return lost_; }
  void Reset() noexcept {
    if (Ready() && !lost_ && ::syscall(SYS_io_uring_register, fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0) < 0)
      std::fprintf(stderr, "UMA: unregister buffers failed (errno=%d). Closing ring.\n", errno);
    data_ = nullptr;
    if (sqes_ && sqes_ != MAP_FAILED) ::munmap(sqes_, sq_bytes_);
    if (map_ && map_ != MAP_FAILED) ::munmap(map_, map_bytes_);
    if (fd_ >= 0) ::close(fd_);
    sqes_ = nullptr;
    map_ = nullptr;
    fd_ = -1;
  }

  // Validate the whole plan before publishing even the first batch. After
  // a terminal wait error, the owner must retire the mapping, not retry in it.
  int Read(int fd, std::span<const ReadRange> ranges) noexcept {
    if (!Ready() || fd < 0) return EBADF;
    for (auto [offset, dest, bytes] : ranges) {
      if (!bytes || offset % kBlock || dest % kBlock || dest >= size_ || bytes > size_ - dest ||
          offset > INT64_MAX - bytes) return EINVAL;
    }
    unsigned count = 0;
    for (auto [offset, dest, bytes] : ranges) {
      while (bytes) {
        const size_t n = std::min(bytes, chunk_ - dest % chunk_);
        requests_[count++] = {{offset, dest, n}, 0};
        if (count == kDepth) {
          if (int error = RunBatch(fd, count)) return error;
          count = 0;
        }
        bytes -= n;
        offset += n;
        dest += n;
      }
    }
    return count ? RunBatch(fd, count) : 0;
  }

 private:
  struct Request {
    ReadRange range;
    size_t prefix;

    int Advance(int result) noexcept {
      if (result < 0) return -result;
      const auto got = static_cast<size_t>(result);
      if (got <= prefix) return ENODATA;
      if (got >= range.bytes) {
        range.bytes = 0;
        return 0;
      }
      // Re-read the last partial sector. An unchanged short tail means EOF,
      // not another opportunity to retry the same bytes indefinitely.
      prefix = got % kBlock;
      range.offset += got - prefix;
      range.dest += got - prefix;
      range.bytes -= got - prefix;
      return 0;
    }
  };

  int RunBatch(int fd, unsigned count) noexcept {
    while (count) {
      for (unsigned i = 0; i < count; ++i) Queue(fd, i, requests_[i].range);
      if (const int error = Submit(count)) return error;
      unsigned retry = 0;
      for (unsigned i = 0; i < count; ++i)
        if (requests_[i].range.bytes) requests_[retry++] = requests_[i];
      count = retry;
    }
    return 0;
  }

  bool Unavailable(int error) noexcept {
    std::fprintf(stderr, "UMA: io_uring fixed buffers unavailable (errno=%d). Check kernel policy and "
                         "RLIMIT_MEMLOCK. Using synchronous reads.\n", error);
    Reset();
    errno = error;
    return false;
  }
  std::atomic_ref<unsigned> Word(unsigned offset) const noexcept {
    return std::atomic_ref<unsigned>(*reinterpret_cast<unsigned*>(map_ + offset));
  }
  void Queue(int fd, unsigned index, ReadRange range) noexcept {
    const auto [offset, dest, bytes] = range;
    const auto& sq = params_.sq_off;
    const unsigned slot = (Word(sq.tail).load(std::memory_order_relaxed) + index) & (params_.sq_entries - 1);
    reinterpret_cast<unsigned*>(map_ + sq.array)[slot] = slot;
    auto& entry = sqes_[slot];
    entry = {};
    entry.opcode = IORING_OP_READ_FIXED;
    entry.fd = fd;
    entry.off = offset;
    entry.addr = reinterpret_cast<uintptr_t>(data_ + dest);
    entry.len = static_cast<unsigned>((bytes + kBlock - 1) & ~(kBlock - 1));
    entry.buf_index = static_cast<uint16_t>(dest / chunk_);
    entry.user_data = index;
  }

  // A denied or broken wait must not hold the cache lock indefinitely.
  static constexpr int kWaitSeconds = 15;
  long Enter(unsigned submit, unsigned wait) noexcept {
    const __kernel_timespec timeout{kWaitSeconds, 0};
    io_uring_getevents_arg args{};
    args.ts = reinterpret_cast<uintptr_t>(&timeout);
    return ::syscall(SYS_io_uring_enter, fd_, submit, wait, IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG,
                     &args, sizeof(args));
  }

  int Submit(unsigned count) noexcept {
    auto tail = Word(params_.sq_off.tail);
    tail.store(tail.load(std::memory_order_relaxed) + count, std::memory_order_release);
    unsigned sent = 0;
    int error = 0;
    while (sent < count) {
      // Await one completion, not the whole batch: the kernel can accept
      // just a prefix. Waiting for an unsubmitted request would deadlock.
      const long n = Enter(count - sent, 1);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) {
        error = n < 0 ? errno : EIO;
        break;
      }
      sent += static_cast<unsigned>(n);
    }
    // A failed partial submit leaves unpublished work in the SQ. Drain the
    // accepted prefix before closing it or reusing the destination on fallback.
    const int result = Drain(sent);
    if (error || lost_) Reset();
    return error ? error : result;
  }

  int Wait(unsigned pending) noexcept {
    if (Enter(0, pending) >= 0 || errno == EINTR) return 0;
    if (errno == ETIME) return ETIMEDOUT;
    pollfd pfd{fd_, POLLIN, 0};
    const int result = ::poll(&pfd, 1, kWaitSeconds * 1000);
    if (result < 0) return errno == EINTR ? 0 : errno;
    if (!result) return ETIMEDOUT;
    if (pfd.revents & POLLNVAL) return EBADF;
    if (pfd.revents & (POLLERR | POLLHUP)) return EIO;
    return pfd.revents & POLLIN ? 0 : EIO;
  }

  int Drain(unsigned pending) noexcept {
    const auto& cq = params_.cq_off;
    auto head = Word(cq.head);
    unsigned next = head.load(std::memory_order_relaxed);
    const unsigned count = pending;
    std::array<bool, kDepth> seen{};
    int error = 0;
    while (pending) {
      const unsigned end = Word(cq.tail).load(std::memory_order_acquire);
      if (next == end) {
        if (const int failed = Wait(pending)) {
          lost_ = true;
          return failed;
        }
        continue;
      }
      if (end - next > pending) {
        lost_ = true;
        return EIO;
      }
      while (next != end && pending) {
        const auto& cqe = reinterpret_cast<io_uring_cqe*>(map_ + cq.cqes)[next & (params_.cq_entries - 1)];
        if (cqe.user_data >= count || seen[cqe.user_data]) {
          lost_ = true;
          return EIO;
        }
        seen[cqe.user_data] = true;
        if (!error) error = requests_[cqe.user_data].Advance(cqe.res);
        ++next;
        --pending;
      }
      head.store(next, std::memory_order_release);
    }
    return error;
  }

  // Closing a ring alone does not guarantee completion of accepted writes.
  bool lost_ = false;
  std::array<Request, kDepth> requests_{};
  int fd_ = -1;
  io_uring_params params_{};
  uint8_t* map_ = nullptr;
  io_uring_sqe* sqes_ = nullptr;
  size_t map_bytes_ = 0, sq_bytes_ = 0;
  uint8_t* data_ = nullptr;
  size_t size_ = 0, chunk_ = 0;
};

// One reusable, bounded window per concurrent reader. Copy only the logical
// range so a padded sector cannot overwrite a neighboring FP8 row or scale.
class FixedWindow {
 public:
  bool Init(size_t bytes) noexcept {
    if (!arena_.Allocate(bytes, kBlock)) return false;
    if (ring_.Register(arena_.Data(), arena_.Size())) return true;
    arena_.Reset();
    return false;
  }
  bool Copy(int fd, uint64_t offset, uint8_t* dst, size_t bytes) noexcept {
    if (!ring_.Ready() || !dst || offset > INT64_MAX || bytes > INT64_MAX - offset) return false;
    while (bytes) {
      const size_t skip = offset % kBlock;
      const size_t n = std::min(bytes, arena_.Size() - skip);
      const ReadRange range{offset - skip, 0, skip + n};
      if (const int error = ring_.Read(fd, {&range, 1})) {
        std::fprintf(stderr, "UMA: fixed read failed (errno=%d). Using buffered reads.\n", error);
        ring_.Reset();
        arena_.Reset();
        return false;
      }
      std::memcpy(dst, arena_.Data() + skip, n);
      offset += n;
      dst += n;
      bytes -= n;
    }
    return true;
  }

 private:
  LockedArena arena_;
  FixedReadRing ring_;
};
}  // namespace crucible::uma
