// The identity folders of one state folder (--state-dir), for the two stores that share it:
//   <root>/<identity>/              slot states and blocks (state_disk.h)
//   <root>/kv_pages_v1/<identity>/  paged KV files (kv_spill_io.h)
// One rule for both: a live engine holds flock(LOCK_EX) on its folder and on the .lock in it, and the disk cap covers the
// engine's own files plus the files of every folder that no live engine holds. An upgrade or a changed option gives a new identity,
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
#include <memory>
#include <set>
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
  const std::unique_ptr<DIR, int (*)(DIR*)> dir(::fdopendir(fd.Get()), ::closedir);
  if (!dir) return errno;
  fd.Release();
  int error = 0;
  for (;;) {
    errno = 0;
    const struct dirent* entry = ::readdir(dir.get());
    if (!entry) { error = errno; break; }
    const std::string_view name = entry->d_name;
    if (name != "." && name != "..") names.emplace_back(name);
  }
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

// The same folder, made when it is missing, with mode 0700. O_PATH: a folder without its read bit opens too, and gets the
// mode through /proc/self/fd, which always names the inode of the fd (state_private_dir.h).
inline StateFd MakeOwnedFolderAt(int parent, const std::string& name) {
  if (::mkdirat(parent, name.c_str(), 0700) != 0 && errno != EEXIST) return StateFd();
  const StateFd at(::openat(parent, name.c_str(), O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  struct stat info{};
  if (!at.Valid() || ::fstat(at.Get(), &info) != 0) return StateFd();
  if (info.st_uid != ::geteuid()) { errno = EPERM; return StateFd(); }
  if ((info.st_mode & 07777) != 0700 &&
      ::chmod(("/proc/self/fd/" + std::to_string(at.Get())).c_str(), 0700) != 0) return StateFd();
  return StateFd(::openat(at.Get(), ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
}

inline bool DiskFull(int error) { return error == ENOSPC || error == EDQUOT; }

// How often a removal or a ledger charge tries a lock that another engine holds for a moment, 1 ms apart. A count, not a
// time, ends each wait: a stopped process with the lock never stops this engine.
inline constexpr int kStateLockTries = 250;
inline void WaitForStateLock() { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }

// The lock file `name` of the open folder `at`: a regular file of this user. Invalid with errno: EPERM when it is another kind of
// file or another user's, ELOOP for a link, or another open error. O_NONBLOCK: a pipe or a device never waits.
inline StateFd OpenStateLock(int at, bool make, const char* name = kStateLockName) {
  StateFd lock(::openat(at, name,
                        O_RDWR | (make ? O_CREAT : 0) | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600));
  if (!lock.Valid()) return lock;
  struct stat info{};
  if (::fstat(lock.Get(), &info) == 0 && S_ISREG(info.st_mode) && info.st_uid == ::geteuid()) return lock;
  lock = StateFd();
  errno = EPERM;
  return lock;
}

// After the flock: `at` still names this lock file. A removal unlinks it, and another start can then make a new one; a
// lock on the old file holds nothing.
inline bool StateLockNamed(int at, int lock) {
  struct stat open{}, named{};
  return ::fstat(lock, &open) == 0 && ::fstatat(at, kStateLockName, &named, AT_SYMLINK_NOFOLLOW) == 0 &&
         open.st_dev == named.st_dev && open.st_ino == named.st_ino;
}

// The hold of one live engine on its identity folder.
struct StateIdentityHold {
  StateFd parent;  // kv_pages_v1 (StateSiblings::Hold); invalid for a folder directly in the state folder
  StateFd folder, lock;
  int error = 0;      // the errno when there is no hold
  bool busy = false;  // another process holds the folder
  bool Ok() const { return lock.Valid(); }
};

// Takes the .lock of the folder that open_folder() makes or opens (a StateFd; invalid: errno) and marks this start as
// its last use. Another engine holds the lock for a moment when it scans or removes an unused folder, so a busy lock and
// a folder that just went away are tried again until `patience` ends (the removal of 30,000 page files, 12.4 GB, took
// 0.3 s on ext4, so 64 GiB needs about 2 s). A lock file that a removal unlinked is no hold.
// The flock on the folder itself comes first. It needs no new inode, so a removal can test it on a full disk where the
// folder has no .lock (StateSiblings::LockForRemoval). It lasts while the caller or a dup keeps `folder` open; a start
// without a hold gives it back at once.
template <class OpenFolder>
StateIdentityHold HoldStateIdentity(OpenFolder open_folder,
                                    std::chrono::milliseconds patience = std::chrono::seconds(5)) {
  const auto deadline = std::chrono::steady_clock::now() + patience;
  for (;;) {
    StateIdentityHold hold;
    hold.folder = open_folder();
    if (!hold.folder.Valid()) {
      hold.error = errno;
    } else if (::flock(hold.folder.Get(), LOCK_EX | LOCK_NB) != 0) {
      hold.error = errno;
      hold.busy = hold.error == EWOULDBLOCK;
    } else {
      StateFd lock = OpenStateLock(hold.folder.Get(), /*make=*/true);
      if (!lock.Valid()) {
        hold.error = errno;
      } else if (::flock(lock.Get(), LOCK_EX | LOCK_NB) != 0) {
        hold.error = errno;
        hold.busy = hold.error == EWOULDBLOCK;
      } else if (!StateLockNamed(hold.folder.Get(), lock.Get())) {
        hold.error = ENOENT;
      } else {
        ::futimens(lock.Get(), nullptr);
        hold.lock = std::move(lock);
        return hold;
      }
      ::flock(hold.folder.Get(), LOCK_UN);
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
    uint64_t left_bytes = 0, left_files = 0;        // the tier files that stay after a failed Remove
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

  // This engine's hold on its own folder, made below the fd of the state folder. The files of old identities may have
  // filled the disk (issue #344): only then they leave for `budget` before the hold, and the start tries once more. In
  // every other case an engine without a hold removes nothing.
  StateIdentityHold Hold(uint64_t budget) {
    StateFd parent;
    const auto open_folder = [&] {
      const size_t slash = own_.find('/');
      if (slash == own_.npos) return MakeOwnedFolderAt(root_.Get(), own_);
      parent = MakeOwnedFolderAt(root_.Get(), own_.substr(0, slash));
      return parent.Valid() ? MakeOwnedFolderAt(parent.Get(), own_.substr(slash + 1)) : StateFd();
    };
    auto hold = HoldStateIdentity(open_folder);
    if (!hold.Ok() && DiskFull(hold.error)) {
      Trim(0, 0, budget, /*force=*/true);
      hold = HoldStateIdentity(open_folder);
    }
    if (hold.Ok()) {
      // A dup shares the flock of the folder, so the lock lasts as long as this object, whatever fd the store keeps.
      own_folder_ = StateFd(::fcntl(hold.folder.Get(), F_DUPFD_CLOEXEC, 0));
      if (!own_folder_.Valid()) {
        hold.error = errno;
        hold.lock = StateFd();
      }
    }
    hold.parent = std::move(parent);
    return hold;
  }

  // How many folders have a count that a scan can use again.
  size_t KeptCounts() const { return walks_.size(); }
  // The bytes of the folders that no live engine held at the last Trim.
  uint64_t Bytes() const { return bytes_.load(std::memory_order_relaxed); }

  // The folders of other identities that no live engine holds now, oldest last use first (a tie goes by name, so the
  // choice does not depend on the directory order). The lock is only tested here, not kept: Remove takes it again. A
  // folder that cannot be read is left out: its bytes are not known, so it neither counts nor leaves. It gives one
  // `walk_error` line.
  // `reuse`: a folder whose directory did not change since an earlier walk gives the count of that walk. A choice of what to
  // remove never comes from such a count (Trim).
  std::vector<Folder> Scan(bool kv_pages = true, bool reuse = false) {
    std::vector<Folder> folders;
    ScanParent(root_.Get(), StateFolderKind::Slots, folders, reuse);
    if (kv_pages) {
      const StateFd parent = Parent(StateFolderKind::KvPages);
      if (parent.Valid()) ScanParent(parent.Get(), StateFolderKind::KvPages, folders, reuse);
      else if (!Absent(errno)) WalkFailed(kKvPagesFolder, errno);
    }
    std::sort(folders.begin(), folders.end(), [](const Folder& x, const Folder& y) {
      return x.used_ns != y.used_ns ? x.used_ns < y.used_ns : x.name < y.name;
    });
    // A folder that something else removed, or that an engine holds now, needs no count.
    if (kv_pages && !walks_.empty()) {
      std::set<std::string_view> found;
      for (const auto& folder : folders) found.insert(folder.name);
      std::erase_if(walks_, [&](const auto& walk) { return !found.contains(walk.first); });
    }
    return folders;
  }

  // Removes the tier files of `folder` under its lock, then the lock and the folder (it stays when other files are in
  // it), and only then lets the lock go. false when a live engine holds it now (it started after the scan), or when it is
  // gone (another engine on this root removed it). One log line for each folder that this call takes files from or fails
  // on: the bytes and files that really left, and with a failure the tier files that stay and the errno of the first one
  // (review state-cap M2). A failed folder waits kRetrySeconds before the next try; a full disk (Btrfs frees the space at
  // its next commit) and a lock that others keep busy are no reason to wait.
  bool Remove(Folder& folder, const char* reason) {
    const StateFd parent = Parent(folder.kind);
    const std::string base = folder.name.substr(folder.name.rfind('/') + 1);
    const StateFd at = parent.Valid() ? OpenOwnedFolderAt(parent.Get(), base) : StateFd();
    if (!at.Valid()) { folder.held = true; return false; }
    StateFd lock;
    int first = LockForRemoval(at.Get(), folder, lock);  // the errno of the first failure
    const bool locked = first == 0;
    // ENOENT: another engine just removed the folder. EBUSY: a live engine has it.
    folder.held = first == ENOENT || first == EBUSY;
    if (!locked && !folder.held) {
      // Nothing more leaves without the lock. Only the files that are there now count: another engine can have removed
      // files since the scan.
      UnlinkTierFiles(at.Get(), folder, folder.removed_files);
      folder.held = !folder.removed_files && !folder.left_files;
    }
    if (folder.held && !folder.removed_files) return false;
    folder.cut = !folder.held;
    if (locked) {
      first = UnlinkTierFiles(at.Get(), folder, UINT64_MAX);
      if (::unlinkat(at.Get(), kStateLockName, 0) != 0 && errno != ENOENT && !first) first = errno;
      // A foreign file keeps the folder: that is not a failure. `lock` closes after this (review state-cap L1).
      folder.gone = ::unlinkat(parent.Get(), base.c_str(), AT_REMOVEDIR) == 0;
      if (folder.gone) walks_.erase(folder.name);
    }
    if (folder.cut && first && !DiskFull(first) && first != EWOULDBLOCK) remove_after_[folder.name] = Now() + kRetrySeconds;
    log_("state_disk remove_dir dir=" + folder.name + " reason=" + reason + " bytes=" +
         std::to_string(folder.removed_bytes) + " files=" + std::to_string(folder.removed_files) + " newest_age_s=" +
         std::to_string(std::max<int64_t>(0, int64_t(::time(nullptr)) - folder.used_ns / kSecondNs)) +
         (folder.cut && first ? " left_files=" + std::to_string(folder.left_files) + " errno=" + std::to_string(first)
                              : std::string()));
    return folder.cut;
  }

  // The disk cap covers the whole state folder: the `own` bytes, the folders that no live engine holds, and `need` (a
  // write that waits) stay at or below `budget`. When they do not, the other folders leave first, oldest last use first;
  // the caller then evicts its own files only for the rest. A held folder does not count: its own engine's cap holds it.
  // The bytes that stay in a failed folder count, so the own files make that room.
  // `force`, or a count older than scan_seconds, scans again.
  TrimCounts Trim(uint64_t own, uint64_t need, uint64_t budget, bool force) {
    // With room for all known bytes, this call only looks for changes: a folder that did not change keeps its count.
    const bool reuse = !force && !StateBytesOver(budget, own, Bytes(), need);
    if (reuse && Now() - scanned_ < scan_seconds_) return {};
    const auto sum = [](const std::vector<Folder>& folders) {
      uint64_t bytes = 0;
      for (const auto& folder : folders) bytes += folder.bytes;
      return bytes;
    };
    auto folders = Scan(/*kv_pages=*/true, reuse);
    uint64_t total = sum(folders);
    // Folders leave only on the counts of a full walk.
    if (reuse && StateBytesOver(budget, own, total, need) &&
        std::any_of(folders.begin(), folders.end(),
                    [&](const Folder& folder) { return !folder.Empty() && !Waiting(remove_after_, folder.name); })) {
      folders = Scan();
      total = sum(folders);
    }
    TrimCounts counts;
    for (auto& folder : folders) {
      if (!StateBytesOver(budget, own, total, need)) break;
      if (folder.Empty() || Waiting(remove_after_, folder.name)) continue;
      // Another engine may have used the folder since the scan, so the bytes that left can differ from its count: only
      // what stays counts from here. Held now, or gone: nothing of it counts.
      total -= std::min(total, folder.bytes);
      if (Remove(folder, "cap")) total += folder.left_bytes;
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
  // Takes the .lock of the folder `at` that the scan found unused into `lock`. Returns 0, EBUSY (a live engine holds it),
  // ENOENT (gone), EWOULDBLOCK (others kept a lock busy) or the errno that stopped it.
  // An engine from before the lock left no .lock: this call makes it, so an engine of that identity cannot start meanwhile.
  // A full disk has no room for it. Then one file leaves first, under the flock of the folder, which each start takes
  // before its .lock (HoldStateIdentity).
  static int LockForRemoval(int at, Folder& folder, StateFd& lock) {
    for (int tries = kStateLockTries;; --tries) {
      lock = OpenStateLock(at, /*make=*/true);
      if (lock.Valid()) return TakeUnusedLock(at, lock.Get());
      if (const int error = errno; !DiskFull(error)) return error;
      if (::flock(at, LOCK_EX | LOCK_NB) == 0) break;
      if (!tries) return EWOULDBLOCK;  // a start or another removal is between the two locks
      WaitForStateLock();
    }
    // An engine can have made its .lock and stopped before this flock.
    lock = OpenStateLock(at, /*make=*/true);
    if (!lock.Valid() && DiskFull(errno)) {
      if (const int error = UnlinkTierFiles(at, folder, 1)) return error;
      lock = OpenStateLock(at, /*make=*/true);
    }
    return lock.Valid() ? TakeUnusedLock(at, lock.Get()) : errno;
  }
  // The exclusive lock of an open .lock. When LOCK_SH works and LOCK_EX does not, only scans of other engines have it,
  // each for a moment: this call waits for them. Returns 0, EBUSY, ENOENT or EWOULDBLOCK as LockForRemoval.
  static int TakeUnusedLock(int at, int lock) {
    constexpr int kHeldTries = 5;  // the first tries of a removal by another engine look like a hold
    int held = 0;
    for (int tries = kStateLockTries; ::flock(lock, LOCK_EX | LOCK_NB) != 0; --tries) {
      if (::flock(lock, LOCK_SH | LOCK_NB) != 0) {
        if (++held == kHeldTries) return EBUSY;
      } else {
        ::flock(lock, LOCK_UN);
        if (tries <= 0) return EWOULDBLOCK;
      }
      WaitForStateLock();
    }
    return StateLockNamed(at, lock) ? 0 : ENOENT;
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
  // The files of the scan that this removal did not take: the count of a folder that it could not read or lock.
  static void KeepRest(Folder& folder) {
    folder.left_bytes = std::max(folder.left_bytes, folder.bytes - std::min(folder.bytes, folder.removed_bytes));
    folder.left_files = std::max(folder.left_files, folder.files - std::min(folder.files, folder.removed_files));
  }
  // Unlinks the tier files in `at` until `limit` files left the folder, and counts the files that stay. Returns 0, or the
  // errno of the first failure.
  static int UnlinkTierFiles(int at, Folder& folder, uint64_t limit) {
    folder.left_bytes = folder.left_files = 0;
    std::vector<std::string> names;
    const int walk = StateFolderNames(at, names);
    int first = 0;
    struct stat info{};
    for (const auto& name : names) {
      if (!TierFile(folder.kind, at, name, info)) continue;
      const bool stays = folder.removed_files >= limit;
      if (!stays && ::unlinkat(at, name.c_str(), 0) == 0) {
        folder.removed_bytes += uint64_t(std::max<off_t>(0, info.st_size));
        ++folder.removed_files;
      } else if (stays || errno != ENOENT) {
        if (!stays && !first) first = errno;
        folder.left_bytes += uint64_t(std::max<off_t>(0, info.st_size));
        ++folder.left_files;
      }
    }
    // Another engine can have removed the folder: then nothing is left. glibc ends such a walk with no error, and another
    // C library can give ENOENT.
    const bool gone = walk && ::fstat(at, &info) == 0 && info.st_nlink == 0;
    if (walk && !gone) KeepRest(folder);
    return first ? first : walk;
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
  void ScanParent(int parent, StateFolderKind kind, std::vector<Folder>& folders, bool reuse) {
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
      } else if (ScanFolder(at.Get(), folder, reuse)) {
        folders.push_back(std::move(folder));
      }
    }
  }
  // false: a live engine holds the folder, or it cannot be read.
  bool ScanFolder(int at, Folder& folder, bool reuse) {
    // Read before the lock test and the walk: a change after this gives another time than the one that stays with the count.
    // That holds only for a directory that had settled before the fstat, so the clock comes first. A walk can take longer
    // than the settle time.
    const int64_t clock_ns = Walk::ClockNs();
    struct stat directory{};
    const bool known = ::fstat(at, &directory) == 0;
    struct stat info{};
    const StateFd lock = OpenStateLock(at, /*make=*/false);
    if (lock.Valid()) {
      if (::flock(lock.Get(), LOCK_SH | LOCK_NB) != 0) return false;  // shared: two scans never see each other as a hold
      if (!StateLockNamed(at, lock.Get())) return false;  // another engine works on the folder now
      ::flock(lock.Get(), LOCK_UN);  // before the walk: a start of that identity must not wait for it
      folder.lock = true;
      if (::fstat(lock.Get(), &info) == 0) folder.used_ns = ModifiedNs(info);
    } else if (errno != ENOENT) {
      WalkFailed(folder.name, errno);  // a link, or a file that is not ours: the folder may be in use
      return false;
    }
    const auto walked = walks_.find(folder.name);
    if (reuse && known && walked != walks_.end() && walked->second.Same(directory)) {
      folder.bytes = walked->second.bytes;
      folder.files = walked->second.files;
      folder.used_ns = std::max(folder.used_ns, walked->second.used_ns);
      return true;
    }
    if (walked != walks_.end()) walks_.erase(walked);
    std::vector<std::string> names;
    if (const int error = StateFolderNames(at, names)) {
      const bool gone = ::fstat(at, &info) == 0 && info.st_nlink == 0;  // another engine removed it meanwhile
      if (!gone) WalkFailed(folder.name, error);
      return false;
    }
    bool all_read = true;
    for (const auto& name : names) {
      errno = 0;
      if (!TierFile(folder.kind, at, name, info)) {
        all_read &= errno == 0 || errno == ENOENT;
        continue;
      }
      folder.bytes += uint64_t(std::max<off_t>(0, info.st_size));
      ++folder.files;
      folder.used_ns = std::max(folder.used_ns, ModifiedNs(info));
    }
    if (folder.Empty() && ::fstat(at, &info) == 0) folder.used_ns = ModifiedNs(info);
    // A store gives a file its name with a rename and never writes to it again, so each change of the tier files changes
    // the directory. The clock of a file system can have steps of some milliseconds: a change just before the walk could
    // have the time of a change just after it, so the count of a folder that changed lately does not stay.
    // The next scan also walks again when a file gave no size (for example EIO).
    if (known && all_read && !folder.Empty() && Walk::Settled(directory, clock_ns))
      walks_[folder.name] = {directory.st_dev, directory.st_ino, ModifiedNs(directory), ChangedNs(directory),
                             folder.bytes, folder.files, folder.used_ns};
    return true;
  }
  static int64_t ChangedNs(const struct stat& info) {
    return int64_t(info.st_ctim.tv_sec) * kSecondNs + info.st_ctim.tv_nsec;
  }
  // The count of a full walk of a folder, and the directory as it was then.
  struct Walk {
    dev_t device;
    ino_t inode;
    int64_t modified_ns, changed_ns;
    uint64_t bytes, files;
    int64_t used_ns;
    bool Same(const struct stat& now) const {
      return device == now.st_dev && inode == now.st_ino && modified_ns == ModifiedNs(now) && changed_ns == ChangedNs(now);
    }
    // 0 without a clock: then no directory is settled.
    static int64_t ClockNs() {
      struct timespec now{};
      return ::clock_gettime(CLOCK_REALTIME, &now) == 0 ? int64_t(now.tv_sec) * kSecondNs + now.tv_nsec : 0;
    }
    static bool Settled(const struct stat& directory, int64_t clock_ns) {
      constexpr int64_t kSettleNs = 2 * kSecondNs;
      return clock_ns > kSettleNs && std::max(ModifiedNs(directory), ChangedNs(directory)) < clock_ns - kSettleNs;
    }
  };

  StateFd root_;
  StateFd own_folder_;  // keeps the flock on the own folder (Hold)
  std::string own_;
  std::function<void(const std::string&)> log_;
  double scan_seconds_;
  std::atomic<uint64_t> bytes_{0};
  double scanned_ = 0;
  // By folder name: the time of the next removal try, and of the next walk_error line. A walk error does not delay a
  // removal: a folder that can be read again counts and leaves as the others do.
  std::map<std::string, double> remove_after_, log_after_;
  std::map<std::string, Walk> walks_;  // by folder name: the last full walk of a folder that had settled
};

}  // namespace crucible
