#pragma once
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

#include "../switches.h"

namespace crucible {
// Returns true only when /proc/self/status reports a single thread ("Threads:\t1").
// Fails closed on open/read errors or truncation so setenv never races another thread.
inline bool IsSingleThreadedProcess() noexcept {
  int fd = -1;
  do {
    fd = ::open("/proc/self/status", O_RDONLY | O_CLOEXEC);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0) return false;
  char buf[8192];
  size_t total = 0;
  bool eof = false;
  while (total < sizeof(buf) - 1) {
    const ssize_t n = ::read(fd, buf + total, sizeof(buf) - 1 - total);
    if (n > 0) {
      total += static_cast<size_t>(n);
    } else if (n == 0) {
      eof = true;
      break;
    } else if (errno != EINTR) {
      ::close(fd);
      return false;
    }
  }
  ::close(fd);
  buf[total] = '\0';
  constexpr const char kKey[] = "Threads:";
  constexpr size_t kKeyLen = sizeof(kKey) - 1;
  const char* line = buf;
  const char* const end = buf + total;
  while (line < end) {
    if (static_cast<size_t>(end - line) >= kKeyLen && std::memcmp(line, kKey, kKeyLen) == 0) {
      const char* p = line + kKeyLen;
      while (p < end && (*p == ' ' || *p == '\t')) ++p;
      if (p < end && *p == '1') {
        ++p;
        return (p == end && eof) || (p < end && (*p == '\n' || *p == '\r' || *p == ' ' || *p == '\t'));
      }
      return false;
    }
    const void* nl = std::memchr(line, '\n', static_cast<size_t>(end - line));
    if (!nl) break;
    line = static_cast<const char*>(nl) + 1;
  }
  return false;
}

inline bool SetRuntimeMemoryDefaults() {
  const bool have_userptr = crucible::SwitchText("HSA_USERPTR_FOR_PAGED_MEM") != nullptr;
  const bool have_paged_svm = crucible::SwitchText("HSA_SVM_FOR_PAGED_MEM") != nullptr;
  const bool have_svm = crucible::SwitchText("HSA_USE_SVM") != nullptr;
  const bool have_xfer = crucible::SwitchText("GPU_PINNED_MIN_XFER_SIZE") != nullptr;
  if (have_userptr && have_paged_svm && have_svm && have_xfer) return true;
  if (!IsSingleThreadedProcess()) {
    errno = EPERM;
    return false;
  }
  // Migrating an SVM range stops every KFD queue, including decode queues.
  if (!have_userptr && setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 0) != 0) return false;
  // Newer ROCr releases select paged SVM independently of the userptr flag.
  if (!have_paged_svm && setenv("HSA_SVM_FOR_PAGED_MEM", "0", 0) != 0) return false;
  if (!have_svm && setenv("HSA_USE_SVM", "0", 0) != 0) return false;
  // CLR measures this threshold in MiB. Stage pageable uploads, rather than
  // pin movable pages. Keep explicit user settings for controlled probes.
  if (!have_xfer && setenv("GPU_PINNED_MIN_XFER_SIZE", "65536", 0) != 0) return false;
  return true;
}

// One KFD allocation for each hipMalloc, rounded to pages, in place of ROCr's fragment allocator, which puts each
// hipMalloc of 2 MiB or less in its own 2 MiB block. A model of many small weights needs it: on the test machine (2026-11-19)
// the default commits 1.769 B for each B requested, the switch 1.002. ROCr reads the
// variable once, at the first hsa_init, so call this before the first HIP call of the process. An explicit value
// stays (controlled probes). The caller selects the model: the Qwen default path does not call it.
inline bool DisableFragmentAllocator() {
  if (!IsSingleThreadedProcess()) {
    errno = EPERM;
    return false;
  }
  return setenv("HSA_DISABLE_FRAGMENT_ALLOCATOR", "1", 0) == 0;
}
}  // namespace crucible
