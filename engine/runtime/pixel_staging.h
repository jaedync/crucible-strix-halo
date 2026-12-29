// Shared FN-09 staging-root confinement for multimodal pixel files across all model families.
// Pure host C++20 with zero HIP dependency.
#pragma once

#include "../exl3/safetensors.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace crucible {

// The names between the slashes of a path. "" and "." name no other folder, so they fall away.
inline std::vector<std::string> PathNames(std::string_view path) {
  std::vector<std::string> names;
  for (size_t at = 0; at < path.size();) {
    const size_t slash = std::min(path.find('/', at), path.size());
    const std::string_view name = path.substr(at, slash - at);
    if (!name.empty() && name != ".") names.emplace_back(name);
    at = slash + 1;
  }
  return names;
}

// An image path below a staging folder: the folder, and the names from there to the file.
struct StagingPath {
  std::string root;
  std::vector<std::string> names;
};

// The server stages pixels in /dev/shm, in the temp folder of the process (TMPDIR) or in /tmp. nullopt for a path that
// is not below one of them, contains NUL bytes, or contains "..".
inline std::optional<StagingPath> SplitStagingPath(const std::string& path) {
  if (path.empty() || path.front() != '/' || path.find('\0') != std::string::npos) return std::nullopt;
  std::error_code error;
  std::filesystem::path temp = std::filesystem::temp_directory_path(error);
  if (!error) temp = std::filesystem::absolute(temp, error);  // TMPDIR can be a relative path
  const std::vector<std::string> names = PathNames(path);
  if (std::find(names.begin(), names.end(), "..") != names.end()) return std::nullopt;
  std::optional<StagingPath> best;
  for (const std::string& root : {std::string("/dev/shm"), std::string("/tmp"), error ? std::string() : temp.string()}) {
    const std::vector<std::string> folder = PathNames(root);
    // "/" confines nothing, so it is no staging folder. The longest folder leaves the fewest names to check.
    if (root.empty() || root.front() != '/' || folder.empty() || names.size() <= folder.size() ||
        !std::equal(folder.begin(), folder.end(), names.begin()))
      continue;
    if (!best || names.size() - folder.size() < best->names.size())
      best = StagingPath{root, {names.begin() + std::ptrdiff_t(folder.size()), names.end()}};
  }
  return best;
}

// Open a regular file below a staging root, or return an empty FdGuard. No component below the staging folder may be a
// symlink (the operator picks the staging folder itself, which can be one), O_NONBLOCK prevents FIFOs from blocking,
// and fstat enforces S_ISREG and non-negative st_size.
inline st::FdGuard OpenBelowStaging(const std::string& path, struct stat* stat_out = nullptr) {
  const std::optional<StagingPath> staged = SplitStagingPath(path);
  if (!staged) return st::FdGuard();
  st::FdGuard folder(::open(staged->root.c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC));
  for (size_t i = 0; i + 1 < staged->names.size() && folder.Get() >= 0; ++i)
    folder = st::FdGuard(
        ::openat(folder.Get(), staged->names[i].c_str(), O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  if (folder.Get() < 0) return st::FdGuard();
  st::FdGuard file(
      ::openat(folder.Get(), staged->names.back().c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
  if (file.Get() < 0) return st::FdGuard();
  struct stat info {};
  if (::fstat(file.Get(), &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 0) return st::FdGuard();
  if (stat_out) *stat_out = info;
  return file;
}

}  // namespace crucible
