// The digest that binds an expert sidecar to the checkpoint it was built from.
#pragma once

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "../../exl3/safetensors.h"
#include "../../runtime/run_on_threads.h"
#include "../../runtime/sha256.h"
#include "config.h"

namespace crucible::deepseekv41 {

inline bool Dsv41IsEngramSidecarName(const std::string& name) {
  static const std::string kSuffix = ".safetensors";
  if (name.size() <= kSuffix.size() ||
      name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) {
    return false;
  }
  const std::string stem = name.substr(0, name.size() - kSuffix.size());
  if (stem == "ngram_embedding") return true;
  const std::string sharded = "ngram_embedding-";
  if (stem.size() > sharded.size() && stem.compare(0, sharded.size(), sharded) == 0) return true;
  const std::string engram = "engram-";
  return stem.size() > engram.size() && stem.compare(0, engram.size(), engram) == 0;
}

// "-" for a missing file. Every other error throws: a fingerprint must not match because a file could not be read.
inline std::string Dsv41FileSha256(const std::string& path) {
  const auto fail = [&](const std::string& why) {
    throw std::runtime_error("deepseek_v41 expert_store: cannot read " + st::BaseName(path) + ": " + why);
  };
  // A Hugging Face snapshot links its files to ../../blobs, so the open follows symlinks.
  const detail::ScopedFd file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
  if (file.fd < 0 && errno == ENOENT) return "-";
  if (file.fd < 0) fail(std::system_category().message(errno));
  struct stat sb{};
  if (::fstat(file.fd, &sb) != 0) fail(std::system_category().message(errno));
  if (!S_ISREG(sb.st_mode) || sb.st_size < 0) fail("not a regular file");
  crucible::Sha256 hash;
  std::vector<uint8_t> storage(std::min<uint64_t>(std::max<uint64_t>(static_cast<uint64_t>(sb.st_size), 1), 1u << 20));
  uint8_t* const buf = storage.data();
  const uint64_t size = static_cast<uint64_t>(sb.st_size);
  for (uint64_t off = 0; off < size;) {
    const ssize_t got = ::pread(file.fd, buf, std::min<uint64_t>(storage.size(), size - off), static_cast<off_t>(off));
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) fail(std::system_category().message(errno));
    if (got == 0) fail("the file became shorter during the read");
    hash.Update(buf, static_cast<size_t>(got));
    // Source shards are read only to bind the sidecar fingerprint; do not leave their pages in
    // the page cache on memory-tight UMA machines.
    (void)::posix_fadvise(file.fd, static_cast<off_t>(off), got, POSIX_FADV_DONTNEED);
    off += static_cast<uint64_t>(got);
  }
  return hash.HexDigest();
}

// Direct source weight files, in the order of the fingerprint. The builder skips the same names.
inline std::vector<std::string> Dsv41SourceWeightNames(const std::string& dir_path) {
  struct CloseDir {
    void operator()(DIR* d) const noexcept { ::closedir(d); }
  };
  const auto fail = [&](const std::string& why) { throw std::runtime_error("deepseek_v41 expert_store: " + why); };
  const std::unique_ptr<DIR, CloseDir> dir(::opendir(dir_path.c_str()));
  if (!dir) fail("cannot list the checkpoint directory: " + std::system_category().message(errno));
  std::vector<std::string> names;
  for (;;) {
    errno = 0;
    const dirent* ent = ::readdir(dir.get());
    if (!ent && errno != 0) fail("cannot list the checkpoint directory: " + std::system_category().message(errno));
    if (!ent) break;
    const std::string name = ent->d_name;
    if (name[0] == '.' || !name.ends_with(".safetensors") || Dsv41IsEngramSidecarName(name)) continue;
    struct stat sb{};
    if (::fstatat(::dirfd(dir.get()), name.c_str(), &sb, 0) != 0) {
      if (errno == ENOENT) continue;  // a dangling link
      fail("cannot read " + name + ": " + std::system_category().message(errno));
    }
    if (S_ISDIR(sb.st_mode)) continue;
    if (!S_ISREG(sb.st_mode)) fail("source weight is not a regular file: " + name);
    names.push_back(name);
  }
  std::sort(names.begin(), names.end());
  return names;
}

// The digest of each file, hashed on up to 8 threads. The checkpoint shards are independent files of several GiB, and one
// core hashes slower than an NVMe drive reads. The first error in the order of `paths` is the one that a loop over the
// files would throw: the threads take the files in order, and a file that is taken always runs to its end.
inline std::vector<std::string> Dsv41FileSha256All(const std::vector<std::string>& paths) {
  constexpr size_t kThreads = 8;
  std::vector<std::string> digests(paths.size());
  std::vector<std::exception_ptr> errors(paths.size());
  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  const auto run = [&]() noexcept {
    while (!failed.load(std::memory_order_relaxed)) {
      const size_t i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= paths.size()) return;
      try {
        digests[i] = Dsv41FileSha256(paths[i]);
        if (digests[i] == "-") failed.store(true, std::memory_order_relaxed);  // the caller refuses a missing shard
      } catch (...) {
        errors[i] = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
      }
    }
  };
  RunOnThreads(std::min(kThreads, paths.size()), run);
  for (size_t i = 0; i < paths.size(); ++i) {
    if (errors[i]) std::rethrow_exception(errors[i]);
    if (digests[i] == "-") break;  // the files after it can be without a digest
  }
  return digests;
}

// The sidecar is bound to the checkpoint metadata and source weight content that determined its
// geometry and packing. This is the same digest tools/build_dsv41_expert_sidecar.py writes into
// manifest.tsv. The source weight lines cover every direct *.safetensors file except the Engram
// sidecars (which are streamed separately and can exceed 128 GiB).
inline std::string Dsv41CheckpointFingerprint(const std::string& checkpoint_dir) {
  std::string base = checkpoint_dir;
  while (base.size() > 1 && base.back() == '/') base.pop_back();
  base += "/";
  std::string text;
  for (const char* name : {"config.json", "quantization_config.json", "model.safetensors.index.json"}) {
    text += std::string(name) + ":" + Dsv41FileSha256(base + name) + "\n";
  }
  const std::vector<std::string> names = Dsv41SourceWeightNames(base);
  std::vector<std::string> paths;
  paths.reserve(names.size());
  for (const auto& name : names) paths.push_back(base + name);
  const std::vector<std::string> digests = Dsv41FileSha256All(paths);
  for (size_t i = 0; i < names.size(); ++i) {
    if (digests[i] == "-") throw std::runtime_error("deepseek_v41 expert_store: source weight disappeared: " + names[i]);
    text += names[i] + ":" + digests[i] + "\n";
  }
  crucible::Sha256 hash;
  hash.Update(reinterpret_cast<const uint8_t*>(text.data()), text.size());
  return hash.HexDigest();
}

}  // namespace crucible::deepseekv41
