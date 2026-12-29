// One stderr line at engine start that names the active switches (the CRUCIBLE_* names of the registry that the
// environment sets, with their values) and the MTP sidecar by size and sha256 prefix. A switch script or a gate reads
// it to see what the engine really runs with. A path names the user, so a value with a '/' prints as "(path)", and the
// sidecar never prints its path.
#pragma once
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../runtime/sha256.h"
#include "../../switches.h"

namespace crucible {
inline std::string ConfigValue(std::string_view value) {
  if (value.empty()) return "(empty)";
  if (value.find('/') != std::string_view::npos) return "(path)";
  return std::string(value.substr(0, 48));
}

inline std::string ActiveConfigLine(const std::vector<std::pair<std::string, std::string>>& set) {
  std::string line = "active config:";
  if (set.empty()) return line + " none";
  for (const auto& [name, value] : set) line += " " + name + "=" + value;
  return line;
}

// No draft head is this large. The limit bounds the time of the hash at the start.
inline constexpr uint64_t kMaxSidecarIdBytes = uint64_t(4) << 30;

// "<bytes>B-sha256:<8 hex>" of an already-open regular file via pread (leaving file offset unchanged),
// or "unreadable" for an invalid descriptor, non-regular file, or file above kMaxSidecarIdBytes.
inline std::string SidecarIdFd(int fd, std::optional<uint64_t>* out_bytes = nullptr) {
  if (out_bytes) *out_bytes = std::nullopt;
  struct stat info{};
  if (fd < 0 || fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 0 ||
      uint64_t(info.st_size) > kMaxSidecarIdBytes)
    return "unreadable";
  Sha256 hash;
  std::vector<uint8_t> buffer(1 << 20);
  uint64_t bytes = 0;
  for (;;) {
    const ssize_t got = pread(fd, buffer.data(), buffer.size(), off_t(bytes));
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) return "unreadable";
    if (got == 0) break;
    if (uint64_t(got) > kMaxSidecarIdBytes - bytes) return "unreadable";
    hash.Update(buffer.data(), size_t(got));
    bytes += uint64_t(got);
  }
  if (out_bytes) *out_bytes = bytes;
  return std::to_string(bytes) + "B-sha256:" + hash.HexDigest().substr(0, 8);
}

// "<bytes>B-sha256:<8 hex>" of the file, or "unreadable" (also for a link, for a file that is not regular and for one
// above the limit).
inline std::string SidecarId(const std::string& path) {
  const struct File {
    int fd;
    ~File() { if (fd >= 0) close(fd); }
  } file{open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW)};
  return SidecarIdFd(file.fd);
}

// The line for the process environment: the registry rows in name order, a build macro never.
// When sidecar_id is supplied, CRUCIBLE_MTP_SIDECAR uses that pre-hashed identity with zero path reopen.
inline std::string ActiveConfig(const std::optional<std::string>& sidecar_id = std::nullopt) {
  std::vector<std::pair<std::string, std::string>> set;
  for (const SwitchInfo& info : kSwitches) {
    if (info.kind == SwitchKind::kBuild) continue;
    const char* text = SwitchText(info);
    if (!text) continue;
    const bool sidecar = std::string_view(info.name) == "CRUCIBLE_MTP_SIDECAR" && *text;
    set.emplace_back(info.name, sidecar ? (sidecar_id ? *sidecar_id : SidecarId(text)) : ConfigValue(text));
  }
  return ActiveConfigLine(set);
}
}  // namespace crucible
