#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <unistd.h>

namespace uma_probe {
// Timings are comparable only after the full transfer. Never use stale errno
// to explain EOF or a zero-length write.
template <class Operation>
int Transfer(size_t bytes, Operation op) {
  for (size_t pos = 0; pos < bytes;) {
    const ssize_t n = op(pos, bytes - pos);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) return errno;
    if (!n) return EIO;
    pos += static_cast<size_t>(n);
  }
  return 0;
}

inline int Read(int fd, uint8_t* dst, size_t bytes, off_t offset) {
  return Transfer(bytes, [&](size_t pos, size_t n) { return ::pread(fd, dst + pos, n, offset + pos); });
}
}  // namespace uma_probe
