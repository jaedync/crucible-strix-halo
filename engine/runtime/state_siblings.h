// The identity folders of one state folder (--state-dir), for the two stores that share it:
//   <root>/<identity>/              slot states and blocks (state_disk.h)
//   <root>/kv_pages_v1/<identity>/  paged KV files (kv_spill_io.h)
// One rule for both: a live engine holds flock(LOCK_EX) on the .lock of its folder, and the disk cap covers the engine's
// own files plus the files of every folder that no live engine holds. An upgrade or a changed option gives a new identity,
// so a store that counts only its own folder leaves a full budget behind each time (issue #344).
// Every step goes through the fd of the parent folder with O_NOFOLLOW, takes only this user's regular files, and only the
// file names that the stores write. So a link or a foreign file in the state folder is never followed or removed.
#pragma once
#include "state_private_dir.h"
#include "state_root.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace crucible {

inline constexpr char kKvPagesFolder[] = "kv_pages_v1";
inline constexpr char kStateLockName[] = ".lock";

enum class StateFolderKind { Slots, KvPages };

// 32 lower-case hex digits (KvPageSpillStore::IdentityDirName).
inline bool KvIdentityDirectoryName(std::string_view name) {
  return name.size() == 32 && name.find_first_not_of("0123456789abcdef") == name.npos;
}

// Every name that the store of `kind` writes in its identity folder, except .lock.
inline bool StateTierFileName(StateFolderKind kind, std::string_view name) {
  const auto made = [&](std::string_view suffix, std::string_view part) {
    return name.size() > 6 && (name.ends_with(suffix) || name.find(part) != name.npos);
  };
  if (kind == StateFolderKind::KvPages) return made(".kvp", ".kvp.tmp.") || made(".gdp", ".gdp.tmp.");
  return made(".state", ".state.tmp.") || made(".state", ".state.dead.") || made(".block", ".block.tmp.") ||
         made(".block", ".block.dead.");
}

// own + others + need > budget, without overflow.
inline bool StateBytesOver(uint64_t budget, uint64_t own, uint64_t others, uint64_t need) {
  return need > budget || own > budget - need || others > budget - need - own;
}

// The names in `folder` without "." and "..". Returns 0, or the errno that stopped the walk (the names before it stay).
// All names come before any work on them, so a removal cannot make the walk skip an entry.
inline int StateFolderNames(int folder, std::vector<std::string>& names) {
  StateFd fd(::openat(folder, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC));  // its own read position
  if (!fd.Valid()) return errno;
  DIR* dir = ::fdopendir(fd.Get());
  if (!dir) return errno;
  fd.Release();
  int error = 0;
  for (;;) {
    errno = 0;
    const struct dirent* entry = ::readdir(dir);
    if (!entry) { error = errno; break; }
    const std::string_view name = entry->d_name;
    if (name != "." && name != "..") names.emplace_back(name);
  }
  ::closedir(dir);
  return error;
}

// The folder `name` of this user in `parent`. Invalid with errno: ENOENT, ENOTDIR or ELOOP (a file or a link), EPERM (it
// belongs to another user), or another open error.
inline StateFd OpenOwnedFolderAt(int parent, const std::string& name) {
  StateFd fd(::openat(parent, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  if (!fd.Valid()) return fd;
  struct stat info{};
  if (::fstat(fd.Get(), &info) == 0 && info.st_uid == ::geteuid()) return fd;
  fd = StateFd();
  errno = EPERM;
  return fd;
}

// The hold of one live engine on its identity folder.
struct StateIdentityHold {
  StateFd folder, lock;
  int error = 0;      // the errno when there is no hold
  bool busy = false;  // another process holds the folder
  bool Ok() const { return lock.Valid(); }
};

// Takes the .lock of the folder that open_folder() makes or opens (a StateFd; invalid: errno) and marks this start as
// its last use. Another engine holds the lock for a moment when it scans or removes an unused folder, so a busy lock and
// a folder that just went away are tried again until `patience` ends (the removal of 30,000 page files, 12.4 GB, took
// 0.3 s on ext4, so 64 GiB needs about 2 s). A lock file that a removal unlinked is no hold.
template <class OpenFolder>
StateIdentityHold HoldStateIdentity(OpenFolder open_folder,
                                    std::chrono::milliseconds patience = std::chrono::seconds(5)) {
  const auto deadline = std::chrono::steady_clock::now() + patience;
  for (;;) {
    StateIdentityHold hold;
    hold.folder = open_folder();
    if (!hold.folder.Valid()) {
      hold.error = errno;
    } else {
      StateFd lock(::openat(hold.folder.Get(), kStateLockName, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600));
      struct stat info{};
      if (!lock.Valid()) {
        hold.error = errno;
      } else if (::flock(lock.Get(), LOCK_EX | LOCK_NB) != 0) {
        hold.error = errno;
        hold.busy = hold.error == EWOULDBLOCK;
      } else if (::fstat(lock.Get(), &info) != 0 || info.st_nlink == 0) {
        hold.error = ENOENT;
      } else {
        ::futimens(lock.Get(), nullptr);
        hold.lock = std::move(lock);
        return hold;
      }
    }
    if ((!hold.busy && hold.error != ENOENT) || std::chrono::steady_clock::now() >= deadline) return hold;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}

// The identity folders that belong to other engines: their bytes, and their removal when the cap needs the room.
// One thread at a time (the constructor of a store, then its writer thread); only Bytes() may run on any thread.
class StateSiblings {
 public:
  struct Folder {
    StateFolderKind kind = StateFolderKind::Slots;
    std::string name;                               // relative to the state folder, as the log lines show it
    uint64_t bytes = 0, files = 0;                  // the tier files at the scan
    uint64_t removed_bytes = 0, removed_files = 0;  // the tier files that Remove removed
    int64_t used_ns = 0;                            // the newest modification time of .lock and the tier files
    bool lock = false;                              // the folder has a .lock
    // cut: Remove ran on it; gone: its folder too; held: a live engine took it, or it went before.
    bool cut = false, gone = false, held = false;
    // Nothing of a store is in it (a folder that keeps only a foreign file): no rule removes or counts it.
    bool Empty() const { return !files && !lock; }
  };
  struct TrimCounts { size_t removed = 0, kept = 0; uint64_t kept_bytes = 0; };

  // `own`: this engine's folder, relative to the state folder. `scan_seconds`: how old a count may be when the cap has
  // room (an engine that stopped leaves a folder that counts from then on).
  StateSiblings(StateFd root, std::string own, std::function<void(const std::string&)> log, double scan_seconds)
      : root_(std::move(root)), own_(std::move(own)), log_(std::move(log)), scan_seconds_(scan_seconds) {}

  // The bytes of the folders that no live engine held at the last Trim.
  uint64_t Bytes() const { return bytes_.load(std::memory_order_relaxed); }

  // The folders of other identities that no live engine holds now, oldest last use first (a tie goes by name, so the
  // choice does not depend on the directory order). The lock is only tested here, not kept: Remove takes it again. A
  // folder that cannot be read is left out: its bytes are not known, so it neither counts nor leaves. It gives one
  // `walk_error` line.
  std::vector<Folder> Scan(bool kv_pages = true) {
    std::vector<Folder> folders;
    ScanParent(root_.Get(), StateFolderKind::Slots, folders);
    if (kv_pages) {
      const StateFd parent = Parent(StateFolderKind::KvPages);
      if (parent.Valid()) ScanParent(parent.Get(), StateFolderKind::KvPages, folders);
      else if (!Absent(errno)) WalkFailed(kKvPagesFolder, errno);
    }
    std::sort(folders.begin(), folders.end(), [](const Folder& x, const Folder& y) {
      return x.used_ns != y.used_ns ? x.used_ns < y.used_ns : x.name < y.name;
    });
    return folders;
  }

  // Removes the tier files of `folder` under its lock, then the lock and the folder (it stays when other files are in
  // it), and only then lets the lock go. false when a live engine holds it now (it started after the scan), or when it is
  // gone (another engine on this root removed it): nothing is removed. One log line for each folder that this call works
  // on: the bytes and files that really left, and with a failure the tier files that stay and the errno of the first one
  // (review state-cap M2). A failed folder waits kRetrySeconds before the next try.
  bool Remove(Folder& folder, const char* reason) {
    const StateFd parent = Parent(folder.kind);
    const std::string base = folder.name.substr(folder.name.rfind('/') + 1);
    const StateFd at = parent.Valid() ? OpenOwnedFolderAt(parent.Get(), base) : StateFd();
    if (!at.Valid()) { folder.held = true; return false; }
    // An engine from before the lock left no .lock: make it, so an engine of that identity cannot start meanwhile.
    const StateFd lock(::openat(at.Get(), kStateLockName, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600));
    int first = lock.Valid() ? 0 : errno;  // the errno of the first failure
    if (first == ENOENT) { folder.held = true; return false; }  // another engine just removed the folder
    if (first == ENOSPC || first == EDQUOT) first = 0;  // a full disk has no room for the lock: the removal makes it
    struct stat info{};
    if (lock.Valid() && (!LockUnused(lock.Get()) || ::fstat(lock.Get(), &info) != 0 || info.st_nlink == 0)) {
      folder.held = true;
      return false;
    }
    folder.cut = true;
    uint64_t left = first ? folder.files : 0;  // tier files that did not leave
    if (!first) {
      std::vector<std::string> names;
      const int walk = StateFolderNames(at.Get(), names);
      for (const auto& name : names) {
        if (!TierFile(folder.kind, at.Get(), name, info)) continue;
        if (::unlinkat(at.Get(), name.c_str(), 0) == 0) {
          folder.removed_bytes += uint64_t(info.st_size);
          ++folder.removed_files;
        } else if (errno != ENOENT) {
          if (!first) first = errno;
          ++left;
        }
      }
      if (walk && !first) first = walk;
      if (::unlinkat(at.Get(), kStateLockName, 0) != 0 && errno != ENOENT && !first) first = errno;
      // A foreign file keeps the folder: that is not a failure. `lock` closes after this (review state-cap L1).
      folder.gone = ::unlinkat(parent.Get(), base.c_str(), AT_REMOVEDIR) == 0;
    }
    if (first) remove_after_[folder.name] = Now() + kRetrySeconds;
    log_("state_disk remove_dir dir=" + folder.name + " reason=" + reason + " bytes=" +
         std::to_string(folder.removed_bytes) + " files=" + std::to_string(folder.removed_files) + " newest_age_s=" +
         std::to_string(std::max<int64_t>(0, int64_t(::time(nullptr)) - folder.used_ns / kSecondNs)) +
         (first ? " left_files=" + std::to_string(left) + " errno=" + std::to_string(first) : std::string()));
    return true;
  }

  // The disk cap covers the whole state folder: the `own` bytes, the folders that no live engine holds, and `need` (a
  // write that waits) stay at or below `budget`. When they do not, the other folders leave first, oldest last use first;
  // the caller then evicts its own files only for the rest. A held folder does not count: its own engine's cap holds it.
  // The bytes that stay in a failed folder count, so the own files make that room.
  // `force`, or a count older than scan_seconds, scans again.
  TrimCounts Trim(uint64_t own, uint64_t need, uint64_t budget, bool force) {
    if (!force && !StateBytesOver(budget, own, Bytes(), need) && Now() - scanned_ < scan_seconds_) return {};
    auto folders = Scan();
    uint64_t total = 0;
    for (const auto& folder : folders) total += folder.bytes;
    TrimCounts counts;
    for (auto& folder : folders) {
      if (!StateBytesOver(budget, own, total, need)) break;
      if (folder.Empty() || Waiting(remove_after_, folder.name)) continue;
      // Held now, or gone: it no longer counts.
      total -= std::min(total, Remove(folder, "cap") ? folder.removed_bytes : folder.bytes);
      counts.removed += folder.gone;
    }
    for (const auto& folder : folders)
      if (!folder.cut && !folder.held && !folder.Empty()) { ++counts.kept; counts.kept_bytes += folder.bytes; }
    bytes_.store(total, std::memory_order_relaxed);
    scanned_ = Now();
    return counts;
  }

 private:
  static constexpr int64_t kSecondNs = 1'000'000'000;
  // Tier files that did not leave are not tried again for this long; their bytes still count against the cap. A walk error
  // logs no new line for this long.
  static constexpr double kRetrySeconds = 3600;

  static double Now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  static int64_t ModifiedNs(const struct stat& info) {
    return int64_t(info.st_mtim.tv_sec) * kSecondNs + info.st_mtim.tv_nsec;
  }
  // The exclusive lock of a folder that the scan found unused. The scan of another engine holds it for a moment.
  static bool LockUnused(int lock) {
    constexpr int kTries = 5;
    for (int i = 0; i < kTries; ++i) {
      if (::flock(lock, LOCK_EX | LOCK_NB) == 0) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  }
  // Not a folder of this user, or not there: nothing of a store, and no error.
  static bool Absent(int error) {
    return error == ENOENT || error == ENOTDIR || error == ELOOP || error == EPERM;
  }
  // `name` in `folder` is a regular file of this user that the store of `kind` wrote. Fills `info`.
  static bool TierFile(StateFolderKind kind, int folder, const std::string& name, struct stat& info) {
    return StateTierFileName(kind, name) && ::fstatat(folder, name.c_str(), &info, AT_SYMLINK_NOFOLLOW) == 0 &&
           S_ISREG(info.st_mode) && info.st_uid == ::geteuid();
  }
  // Opened for each use: another engine can make kv_pages_v1 after this one started.
  StateFd Parent(StateFolderKind kind) const {
    if (kind == StateFolderKind::KvPages) return OpenOwnedFolderAt(root_.Get(), kKvPagesFolder);
    return StateFd(::openat(root_.Get(), ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  }
  static bool Waiting(const std::map<std::string, double>& until, const std::string& name) {
    const auto found = until.find(name);
    return found != until.end() && Now() < found->second;
  }
  void WalkFailed(const std::string& name, int error) {
    if (Waiting(log_after_, name)) return;
    log_after_[name] = Now() + kRetrySeconds;
    log_("state_disk walk_error dir=" + name + " errno=" + std::to_string(error));
  }
  void ScanParent(int parent, StateFolderKind kind, std::vector<Folder>& folders) {
    const bool kv = kind == StateFolderKind::KvPages;
    std::vector<std::string> names;
    if (const int error = StateFolderNames(parent, names)) WalkFailed(kv ? kKvPagesFolder : "root", error);
    for (const auto& base : names) {
      if (kv ? !KvIdentityDirectoryName(base) : !StateIdentityDirectoryName(base)) continue;
      Folder folder;
      folder.kind = kind;
      folder.name = kv ? std::string(kKvPagesFolder) + "/" + base : base;
      if (folder.name == own_) continue;
      const StateFd at = OpenOwnedFolderAt(parent, base);
      if (!at.Valid()) {
        if (!Absent(errno)) WalkFailed(folder.name, errno);
      } else if (ScanFolder(at.Get(), folder)) {
        folders.push_back(std::move(folder));
      }
    }
  }
  // false: a live engine holds the folder, or it cannot be read.
  bool ScanFolder(int at, Folder& folder) {
    struct stat info{};
    const StateFd lock(::openat(at, kStateLockName, O_RDWR | O_CLOEXEC | O_NOFOLLOW));
    if (lock.Valid()) {
      if (::flock(lock.Get(), LOCK_SH | LOCK_NB) != 0) return false;  // shared: two scans never see each other as a hold
      ::flock(lock.Get(), LOCK_UN);  // before the walk: a start of that identity must not wait for it
      folder.lock = true;
      if (::fstat(lock.Get(), &info) == 0) folder.used_ns = ModifiedNs(info);
    } else if (errno != ENOENT) {
      WalkFailed(folder.name, errno);  // a link, or a file that is not ours: the folder may be in use
      return false;
    }
    std::vector<std::string> names;
    if (const int error = StateFolderNames(at, names)) {
      const bool gone = ::fstat(at, &info) == 0 && info.st_nlink == 0;  // another engine removed it meanwhile
      if (!gone) WalkFailed(folder.name, error);
      return false;
    }
    for (const auto& name : names) {
      if (!TierFile(folder.kind, at, name, info)) continue;
      folder.bytes += uint64_t(info.st_size);
      ++folder.files;
      folder.used_ns = std::max(folder.used_ns, ModifiedNs(info));
    }
    if (folder.Empty() && ::fstat(at, &info) == 0) folder.used_ns = ModifiedNs(info);
    return true;
  }

  StateFd root_;
  std::string own_;
  std::function<void(const std::string&)> log_;
  double scan_seconds_;
  std::atomic<uint64_t> bytes_{0};
  double scanned_ = 0;
  // By folder name: the time of the next removal try, and of the next walk_error line. A walk error does not delay a
  // removal: a folder that can be read again counts and leaves as the others do.
  std::map<std::string, double> remove_after_, log_after_;
};

}  // namespace crucible
