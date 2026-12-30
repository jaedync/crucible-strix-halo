// Page-backed host memory for fixed NVMe reads. Mapping alignment alone does
// not imply contiguous physical pages or a particular GPU PTE size.
#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace crucible::uma {
inline constexpr size_t kHugePage = 2u << 20;
inline constexpr size_t kBlock = 4096;

class LockedArena {
 public:
  LockedArena() = default;
  LockedArena(const LockedArena&) = delete;
  LockedArena& operator=(const LockedArena&) = delete;
  ~LockedArena() { Reset(); }

  // Keep the unused alignment padding inaccessible. One munmap also releases
  // the lock, including on partial setup failure. Small CPU-only row windows
  // need block rounding rather than a full huge page per reader.
  bool Allocate(size_t bytes, size_t quantum = kHugePage) noexcept {
    if (data_ || !bytes || (quantum != kHugePage && quantum != kBlock) || bytes > SIZE_MAX - 2 * kHugePage)
      return false;
    const size_t size = (bytes + quantum - 1) & ~(quantum - 1);
    void* base = ::mmap(nullptr, size + kHugePage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) return false;
    mapping_ = base;
    size_ = size;
    const auto start = reinterpret_cast<uintptr_t>(base);
    data_ = reinterpret_cast<uint8_t*>((start + kHugePage - 1) & ~(kHugePage - 1));
    if (::mprotect(data_, size_, PROT_READ | PROT_WRITE) != 0) {
      Reset();
      return false;
    }
    if (size >= kHugePage && ::madvise(data_, size, MADV_HUGEPAGE) != 0)
      std::fprintf(stderr, "UMA: MADV_HUGEPAGE failed (errno=%d). Using regular pages.\n", errno);
    if (::syscall(SYS_mlock2, data_, size, MLOCK_ONFAULT) != 0) {
      std::fprintf(stderr, "UMA: mlock2 failed for %zu bytes (errno=%d). Check RLIMIT_MEMLOCK. "
                           "Using fallback memory.\n", size, errno);
      Reset();
      return false;
    }
    return true;
  }

  void Reset() noexcept {
    if (data_ && ::munmap(mapping_, size_ + kHugePage) != 0)
      std::fprintf(stderr, "UMA: munmap failed (errno=%d).\n", errno);
    mapping_ = nullptr;
    data_ = nullptr;
    size_ = 0;
  }
  uint8_t* Data() const noexcept { return data_; }
  size_t Size() const noexcept { return size_; }

 private:
  void* mapping_ = nullptr;
  uint8_t* data_ = nullptr;
  size_t size_ = 0;
};
}  // namespace crucible::uma
