// Checkpoint identity is shared by the on-disk state tier and in-memory vision tokens.
#pragma once

#include "../exl3/safetensors.h"
#include "sha256.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace crucible {
// Upper bounds for FileSha256 and sidecar hashing (matching each loader's own byte cap).
inline constexpr uint64_t kFileShaMaxBytes = uint64_t(4) << 30;               // 4 GiB (matches kMaxSidecarIdBytes)
inline constexpr uint64_t kCheckpointJsonMaxBytes = uint64_t(64) << 20;       // 64 MiB for checkpoint metadata JSONs

enum class FileShaError { kOk, kOpenFailed, kSymlink, kNotRegular, kTooLarge, kReadError };

inline std::string FileSha256Bounded(const std::filesystem::path& path, uint64_t max_bytes, bool follow_symlinks,
                                     FileShaError* err_out = nullptr, int* errno_out = nullptr) {
  const auto fail = [&](FileShaError why, int err = 0) -> std::string {
    if (err_out) *err_out = why;
    if (errno_out) *errno_out = err;
    return {};
  };
  int flags = O_RDONLY | O_CLOEXEC | O_NONBLOCK;
  if (!follow_symlinks) flags |= O_NOFOLLOW;
  const st::FdGuard fd(::open(path.c_str(), flags));
  if (fd.Get() < 0) {
    const int err = errno;
    return fail(err == ELOOP ? FileShaError::kSymlink : FileShaError::kOpenFailed, err);
  }
  struct stat st{};
  if (::fstat(fd.Get(), &st) != 0) return fail(FileShaError::kOpenFailed, errno);
  if (!S_ISREG(st.st_mode)) return fail(FileShaError::kNotRegular);
  if (st.st_size < 0 || uint64_t(st.st_size) > max_bytes) return fail(FileShaError::kTooLarge);
  Sha256 hash;
  std::array<uint8_t, 65536> buf{};
  uint64_t total = 0;
  for (;;) {
    const ssize_t n = ::read(fd.Get(), buf.data(), buf.size());
    if (n < 0) {
      if (errno == EINTR) continue;
      return fail(FileShaError::kReadError, errno);
    }
    if (n == 0) break;
    if (uint64_t(n) > max_bytes - total) return fail(FileShaError::kTooLarge);
    hash.Update(buf.data(), static_cast<size_t>(n));
    total += static_cast<size_t>(n);
  }
  if (err_out) *err_out = FileShaError::kOk;
  if (errno_out) *errno_out = 0;
  return hash.HexDigest();
}

// "" when the file cannot be read or exceeds max_bytes (allows symlinks when follow_symlinks=true for
// /proc/self/exe and HF snapshots; rejects FIFOs/dirs and enforces the byte cap).
inline std::string FileSha256(const std::filesystem::path& path, uint64_t max_bytes = kFileShaMaxBytes,
                              bool follow_symlinks = true) {
  return FileSha256Bounded(path, max_bytes, follow_symlinks);
}

// The checkpoint identity of the gate records (tools/gates.py checkpoint_identity).
inline std::string CheckpointSha256(const std::filesystem::path& checkpoint) {
  std::string text;
  for (const char* name : {"config.json", "quantization_config.json", "model.safetensors.index.json"}) {
    const std::string sha = FileSha256(checkpoint / name, kCheckpointJsonMaxBytes, /*follow_symlinks=*/true);
    text += std::string(name) + ":" + (sha.empty() ? "-" : sha) + "\n";
  }
  // The weight files themselves, cheaply: name, size and modification time (a changed file gives a new identity).
  std::vector<std::string> weights;
  std::error_code error;
  for (const auto& item : std::filesystem::directory_iterator(checkpoint, error)) {
    const std::string name = item.path().filename();
    struct stat info{};
    if (!name.ends_with(".safetensors") || ::stat(item.path().c_str(), &info) != 0) continue;
    weights.push_back(name + ":" + std::to_string(info.st_size) + ":" + std::to_string(info.st_mtim.tv_sec) + "." +
                      std::to_string(info.st_mtim.tv_nsec));
  }
  std::sort(weights.begin(), weights.end());
  for (const auto& item : weights) text += item + "\n";
  Sha256 hash;
  hash.Update(reinterpret_cast<const uint8_t*>(text.data()), text.size());
  return hash.HexDigest();
}

}  // namespace crucible
