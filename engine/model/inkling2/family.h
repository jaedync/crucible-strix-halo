// Pre-HIP checkpoint family detection for inkling2_loop checkpoints.
// Host only: inspects top-level model_type in config.json without reading weights.
#pragma once

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

#include "../../exl3/safetensors.h"

namespace crucible::inkling2 {

inline constexpr char kModelType[] = "inkling2_loop";
inline constexpr size_t kMaxConfigBytes = 1ULL << 20;

inline std::string ReadConfigFileBounded(const std::string& path, size_t max_bytes = kMaxConfigBytes) {
  // Omit O_NOFOLLOW so Hugging Face snapshot symlinks to ../../blobs/<sha256> remain valid.
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) {
    throw std::runtime_error("inkling2: cannot open " + st::BaseName(path) + ": " + std::strerror(errno));
  }
  struct stat sb{};
  if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode)) {
    ::close(fd);
    throw std::runtime_error("inkling2: config file is not a regular file: " + st::BaseName(path));
  }
  if (sb.st_size > 0 && uint64_t(sb.st_size) > max_bytes) {
    ::close(fd);
    throw std::runtime_error("inkling2: config.json exceeds size limit: " + st::BaseName(path));
  }
  std::string text;
  if (sb.st_size > 0) text.reserve(size_t(sb.st_size));
  char buf[4096];
  while (true) {
    const size_t remain = (max_bytes - text.size()) + 1;
    const size_t want = remain < sizeof(buf) ? remain : sizeof(buf);
    const ssize_t got = ::read(fd, buf, want);
    if (got < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      ::close(fd);
      throw std::runtime_error("inkling2: cannot read " + st::BaseName(path) + ": " + std::strerror(err));
    }
    if (got == 0) break;
    if (size_t(got) > max_bytes - text.size()) {
      ::close(fd);
      throw std::runtime_error("inkling2: config.json exceeds size limit: " + st::BaseName(path));
    }
    text.append(buf, size_t(got));
  }
  ::close(fd);
  return text;
}

inline bool RegularFileExistsNonBlocking(const std::string& path) {
  // Omit O_NOFOLLOW so Hugging Face snapshot symlinks to ../../blobs/<sha256> remain valid.
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) {
    if (errno == ENOENT) return false;
    throw std::runtime_error("inkling2: cannot open " + st::BaseName(path) + ": " + std::strerror(errno));
  }
  struct stat sb{};
  const bool ok = (::fstat(fd, &sb) == 0 && S_ISREG(sb.st_mode));
  ::close(fd);
  if (!ok) {
    throw std::runtime_error("inkling2: sidecar is not a regular file: " + st::BaseName(path));
  }
  return true;
}

inline bool IsInkling2ConfigText(const std::string& text) noexcept {
  try {
    st::Scanner s(text, "config.json", /*recover=*/true);
    std::optional<std::string> type;
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string key = s.Str();
      s.Expect(':');
      if (key == "model_type" && s.Peek('"')) {
        type = s.Str();
      } else {
        if (key == "model_type") type.reset();
        s.Skip();
      }
      s.Separator('}');
    }
    s.Expect('}');
    s.Finish();
    return type && *type == kModelType;
  } catch (...) {
    return false;
  }
}

// Returns true iff DIR/config.json is a JSON object whose top-level model_type is "inkling2_loop".
// Nested objects do not count; any read or parse failure returns false so the caller fails closed.
inline bool IsInkling2Checkpoint(const std::string& dir) noexcept {
  try {
    return IsInkling2ConfigText(ReadConfigFileBounded(dir + "/config.json"));
  } catch (...) {
    return false;
  }
}

}  // namespace crucible::inkling2
