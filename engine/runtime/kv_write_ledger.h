// The daily write ledger that all paged KV engines on one state folder share: kv_pages_v1/write-ledger, one line
// "YYYYMMDD BYTES". It keeps the count of the SSD wear guard (kv_spill_budget.h) across restarts.
#pragma once

#include "kv_page_pool.h"
#include "state_private_dir.h"
#include "state_siblings.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace crucible {

// The bytes that all engines on one state folder wrote on one local day (YYYYMMDD). day 0: no count.
struct KvDayWrites {
  uint64_t day = 0;
  uint64_t bytes = 0;
};

// Each change of the ledger is a read, an add and a rename under flock(LOCK_EX) on write-ledger.lock, which no engine
// removes. The kernel drops the lock at a kill. Only the holder of the lock makes a staging file, so each staging file that
// it finds comes from a killed engine and leaves. Safe on any thread.
// An engine that stops while others keep the lock busy parks its bytes: it makes an empty file with the day and the bytes in
// the name, which needs no lock and is whole or not there. The next holder of the lock takes the bytes and removes the name.
class KvWriteLedger {
 public:
  // folder: the open kv_pages_v1. It stays open longer than this object.
  KvWriteLedger(int folder, std::function<void(const std::string&)> log) : folder_(folder), log_(std::move(log)) {}
  KvWriteLedger(const KvWriteLedger&) = delete;
  KvWriteLedger& operator=(const KvWriteLedger&) = delete;
  ~KvWriteLedger() {
    try {
      Stop();
    } catch (...) {  // no memory, or the log threw: the engine still stops cleanly, and Park() needs no memory
      if (pending_.day && pending_.bytes) Park();
    }
  }

  // The start of an engine: the bytes of today that the file has.
  uint64_t Start(uint64_t today) {
    std::lock_guard<std::mutex> lock(mu_);
    start_day_ = today;
    const StateFd held = Lock(kStateLockTries);
    int error = held.Valid() ? 0 : errno;
    // Without the lock the number is still right: a rename replaces the whole file.
    KvDayWrites file;
    if (const int failed = Read(file)) error = failed;
    if (file.day > today) ahead_day_ = file.day;
    const uint64_t before = file.day == today ? file.bytes : 0;
    if (error) {
      Report(error);
      return before;
    }
    // Parked bytes of today go to the file. A start with none leaves pending_ as it was.
    const uint64_t charged_day = pending_.day;
    if (today > pending_.day) pending_ = {today, 0};
    error = Settle(file);
    const uint64_t waiting = pending_.day == today ? pending_.bytes : 0;
    if (!pending_.bytes) pending_.day = charged_day;
    Report(error);
    return error ? KvSaturatingAdd(before, waiting) : file.day == today ? file.bytes : 0;
  }

  // Adds the bytes of one write and returns the count of that day for all engines. After an error, or when others keep
  // the lock busy, the bytes wait for the next charge and the count is empty. Bytes of day 0 count for no day.
  KvDayWrites Charge(uint64_t day, uint64_t bytes) {
    if (day == 0) return {};
    std::lock_guard<std::mutex> lock(mu_);
    if (day > pending_.day) pending_ = {day, 0};
    if (day == pending_.day) pending_.bytes = KvSaturatingAdd(pending_.bytes, bytes);
    if (pending_.day == 0 || pending_.bytes == 0) return {};
    const StateFd held = Lock(kStateLockTries);
    KvDayWrites file;
    int error = held.Valid() ? Read(file) : errno;
    if (!error) error = Settle(file);
    Report(error);
    return error ? KvDayWrites{} : file;
  }

 private:
  static constexpr char kName[] = "write-ledger";
  static constexpr char kLockName[] = "write-ledger.lock";
  static constexpr char kStagingPrefix[] = "write-ledger.tmp.";
  static constexpr size_t kMaxFileBytes = 256;
  // A parked name is a staging name with the number "0", the day (20 digits), the bytes (20 digits) and a serial. The other
  // staging numbers start at 1 and have no leading zero. An engine before this rule removes the name as a staging file.
  static constexpr size_t kParkedDigits = 20;

  // The wait has an end, so a stopped process with the lock never stops this engine. A holder of the lock looks for parked
  // names at its own stop, after its last hold. So the engine that parked needs one more try of the lock, with no wait: when
  // that try fails, the holder is an engine that still has to look, and when it succeeds, this engine takes the bytes.
  void Stop() {
    if (pending_.day == 0) pending_.day = start_day_;
    if (pending_.day == 0) return;  // no start and no charge
    int tries = kStateLockTries;
    // The count of rounds is for a name that cannot be removed.
    for (int rounds = kStateLockTries; rounds && (pending_.bytes || HasParked()); --rounds) {
      const StateFd held = Lock(std::exchange(tries, 0));
      KvDayWrites file;
      int error = held.Valid() ? Read(file) : errno;
      if (!error) error = Settle(file);
      if (!error) continue;
      if (!pending_.bytes) return;
      const uint64_t bytes = pending_.bytes;
      if (const int failed = Park()) {
        pending_.bytes = 0;
        log_("kv-pool: write-ledger errno=" + std::to_string(failed) + " (the stop lost the count of " +
             std::to_string(bytes) + " bytes)");
        return;
      }
      if (error != EWOULDBLOCK) return;  // the file cannot change now: the next engine takes the bytes
    }
  }

  // With the lock. `file`: the line of the file, then the line after this call. Adds the bytes that wait and the parked bytes.
  // Returns 0 or the errno; after an error all these bytes wait in memory.
  int Settle(KvDayWrites& file) {
    Sweep();
    if (file.day > pending_.day && file.day != ahead_day_) {
      pending_.bytes = 0;  // after midnight another engine counts the new day already
      file = {};
      return 0;
    }
    if (!pending_.bytes) return 0;
    if (file.day != pending_.day) file = {pending_.day, 0};
    file.bytes = KvSaturatingAdd(file.bytes, pending_.bytes);
    const int error = Write(file);
    if (!error) pending_.bytes = 0;
    return error;
  }

  // The day and the bytes of a parked name. day 0: another name.
  static KvDayWrites Parked(std::string_view name) {
    if (!name.starts_with(kStagingPrefix)) return {};
    name.remove_prefix(sizeof kStagingPrefix - 1);
    if (name.size() < 2 + 2 * kParkedDigits || name[0] != '0' || name.find_first_not_of("0123456789") != name.npos) return {};
    KvDayWrites parked;
    const char* const day = name.data() + 1;
    const char* const bytes = day + kParkedDigits;
    if (std::from_chars(day, bytes, parked.day).ec != std::errc{} ||
        std::from_chars(bytes, bytes + kParkedDigits, parked.bytes).ec != std::errc{}) return {};
    return parked.day ? parked : KvDayWrites{};
  }

  // Moves the bytes that wait to a parked name. It takes no memory and no lock. Returns 0 or the errno.
  int Park() noexcept {
    char name[sizeof kStagingPrefix + 1 + 3 * kParkedDigits];
    for (uint64_t serial = 0;; ++serial) {
      std::snprintf(name, sizeof name, "%s0%020llu%020llu%llu", kStagingPrefix, static_cast<unsigned long long>(pending_.day),
                    static_cast<unsigned long long>(pending_.bytes), static_cast<unsigned long long>(serial));
      const StateFd made(::openat(folder_, name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
      if (made.Valid()) break;
      if (errno != EEXIST && errno != EINTR) return errno;
    }
    pending_.bytes = 0;
    SyncFd(folder_);  // a failure here loses the count only at a power loss
    return 0;
  }

  // Whether a parked name of the day of pending_, or of an earlier day, is there.
  bool HasParked() const {
    std::vector<std::string> names;
    StateFolderNames(folder_, names);
    return std::any_of(names.begin(), names.end(), [&](const std::string& name) {
      const uint64_t day = Parked(name).day;
      return day && day <= pending_.day;
    });
  }

  // Invalid with errno when there is no lock. The wait has an end (`tries`): a charge can come later.
  StateFd Lock(int tries) {
    StateFd lock = OpenStateLock(folder_, /*make=*/true, kLockName);
    if (!lock.Valid()) return lock;
    for (; ::flock(lock.Get(), LOCK_EX | LOCK_NB) != 0; --tries) {
      if (const int error = errno; error != EWOULDBLOCK || !tries) {
        lock = StateFd();
        errno = error;
        return lock;
      }
      WaitForStateLock();
    }
    return lock;
  }

  // Removes the staging files of killed engines, and moves parked bytes of the day of pending_ to pending_. A parked name of a
  // later day stays for an engine of that day. The bytes leave the disk before the file has them: a kill between the two loses
  // them, as it loses all bytes that wait in memory, and no kill counts them twice.
  // An error here is no failure: a staging name that stays stops one charge at most, and its bytes wait for the next name.
  void Sweep() {
    std::vector<std::string> names;
    StateFolderNames(folder_, names);
    struct stat info{};
    for (const std::string& name : names) {
      if (!name.starts_with(kStagingPrefix)) continue;
      const std::string_view number = std::string_view(name).substr(sizeof kStagingPrefix - 1);
      if (number.empty() || number.find_first_not_of("0123456789") != number.npos) continue;
      const KvDayWrites parked = Parked(name);
      if (parked.day > pending_.day) continue;
      if (::fstatat(folder_, name.c_str(), &info, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(info.st_mode) &&
          info.st_uid == ::geteuid() && ::unlinkat(folder_, name.c_str(), 0) == 0 && parked.day == pending_.day)
        pending_.bytes = KvSaturatingAdd(pending_.bytes, parked.bytes);
    }
  }

  // Returns 0 or the errno of a read that failed. No file, or a file that no engine wrote, gives an empty count.
  int Read(KvDayWrites& out) const {
    const StateFd fd(::openat(folder_, kName, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    if (!fd.Valid()) return errno == ENOENT || errno == ELOOP ? 0 : errno;
    struct stat info{};
    if (::fstat(fd.Get(), &info) != 0) return errno;
    if (!S_ISREG(info.st_mode) || info.st_uid != ::geteuid() || info.st_size < 0 ||
        info.st_size > off_t(kMaxFileBytes))
      return 0;
    char text[kMaxFileBytes + 1];
    size_t total = 0;
    while (total < sizeof text) {
      const ssize_t got = ::read(fd.Get(), text + total, sizeof text - total);
      if (got < 0) {
        if (errno == EINTR) continue;
        return errno;
      }
      if (got == 0) break;
      total += size_t(got);
    }
    if (total == 0 || total > kMaxFileBytes || text[total - 1] != '\n') return 0;
    const std::string_view line(text, total - 1);
    const size_t space = line.find(' ');
    if (space == std::string_view::npos || space == 0 || space + 1 >= line.size()) return 0;
    const std::string_view day_sv = line.substr(0, space);
    const std::string_view bytes_sv = line.substr(space + 1);
    KvDayWrites read;
    const auto [dptr, dec] = std::from_chars(day_sv.data(), day_sv.data() + day_sv.size(), read.day);
    const auto [bptr, bec] = std::from_chars(bytes_sv.data(), bytes_sv.data() + bytes_sv.size(), read.bytes);
    if (dec != std::errc{} || dptr != day_sv.data() + day_sv.size()) return 0;
    if (bec != std::errc{} || bptr != bytes_sv.data() + bytes_sv.size()) return 0;
    out = read;
    return 0;
  }

  // Writes all of `text`: a signal or a short write does not end it. Returns 0 or the errno.
  static int WriteAll(int fd, std::string_view text) {
    while (!text.empty()) {
      const ssize_t done = ::write(fd, text.data(), text.size());
      if (done < 0 && errno == EINTR) continue;
      if (done <= 0) return done < 0 ? errno : ENOSPC;
      text.remove_prefix(size_t(done));
    }
    return 0;
  }

  static int SyncFd(int fd) {
    for (;;) {
      if (::fsync(fd) == 0) return 0;
      if (errno != EINTR) return errno;
    }
  }

  // Replaces the file with a rename, so a reader sees the old line or the new one. Returns 0 or the errno.
  int Write(const KvDayWrites& count) {
    const std::string line = std::to_string(count.day) + " " + std::to_string(count.bytes) + "\n";
    const std::string staging = kStagingPrefix + std::to_string(++staging_serial_);
    StateFd fd(::openat(folder_, staging.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
    if (!fd.Valid()) return errno;
    int error = WriteAll(fd.Get(), line);
    if (!error) error = SyncFd(fd.Get());
    if (::close(fd.Release()) != 0 && !error) error = errno;
    if (!error && ::renameat(folder_, staging.c_str(), folder_, kName) != 0) error = errno;
    if (error) {
      ::unlinkat(folder_, staging.c_str(), 0);
      return error;
    }
    // Sync the directory entry after the atomic rename. Do not return or throw a dir-sync error after
    // renameat succeeded, or Charge() would retain pending_.bytes and double-count on retry.
    if (const int dir_err = SyncFd(folder_); dir_err != 0) {
      try {
        Report(dir_err);
      } catch (...) {
        failing_ = true;
      }
    }
    return 0;
  }

  // One line for each run of failures.
  void Report(int error) {
    if (error && !failing_) log_("kv-pool: write-ledger errno=" + std::to_string(error) + " (the count waits in memory)");
    failing_ = error != 0;
  }

  const int folder_;
  const std::function<void(const std::string&)> log_;
  std::mutex mu_;
  KvDayWrites pending_;     // charged and not in the file: the newest day only
  uint64_t start_day_ = 0;  // the day of the last start
  uint64_t ahead_day_ = 0;  // a later day than today in the file at the start: from a clock that was ahead
  uint64_t staging_serial_ = 0;
  bool failing_ = false;
};

}  // namespace crucible
