// Identity, options, NVMe thermal probe, and aligned direct I/O helpers for the NVMe state tier.
#pragma once

#include "conversation_resume.h"
#include "nvme_controller.h"
#include "retained_prefix.h"
#include "sha256.h"
#include "snapshot_bytes.h"
#include "state_epoch.h"
#include "state_private_dir.h"
#include "state_format.h"
#include "state_root.h"
#include "state_siblings.h"
#include "state_switches.h"
#include "state_disk_limits.h"
#include "../switches.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysmacros.h>
#include <unistd.h>

namespace crucible {
// The process identity that a state belongs to ("Key"). Any change of the state epoch
// (state_epoch.h: the code that writes state bytes; an unstamped binary uses its own sha256), the checkpoint metadata or
// a state-changing engine setting (state_switches.h) gives a new directory, so a state is never read by code that
// would write other bytes.
struct StateDiskIdentity { std::string sha, directory; };
inline std::string StateSha(const std::string& text) {
  return StateSha256(reinterpret_cast<const uint8_t*>(text.data()), text.size());
}
inline StateDiskIdentity StateDiskIdentityFor(const std::string& epoch, const std::string& checkpoint_sha,
                                              std::vector<std::string> settings) {
  std::sort(settings.begin(), settings.end());
  std::string joined;
  for (const auto& item : settings) joined += item + "\n";
  const std::string settings_sha = StateSha(joined);
  const std::string text = "binary=" + epoch + "\ncheckpoint=" + checkpoint_sha + "\nsettings=" + settings_sha + "\n";
  return {StateSha(text), epoch.substr(0, 16) + "-" + checkpoint_sha.substr(0, 16) + "-" + settings_sha.substr(0, 16)};
}
// Upper bounds for FileSha256 and sidecar hashing (matching each loader's own byte cap).
inline constexpr uint64_t kFileShaMaxBytes = uint64_t(4) << 30;               // 4 GiB (matches kMaxSidecarIdBytes)
inline constexpr uint64_t kCheckpointJsonMaxBytes = uint64_t(64) << 20;       // 64 MiB for checkpoint metadata JSONs
inline constexpr uint64_t kAblateSidecarMaxBytes = uint64_t(16) << 20;        // matches ablation_core.h kAblationMaxBytes
inline constexpr uint64_t kRouterBiasSidecarMaxBytes = uint64_t(256) << 10;   // matches router_bias.h kRouterBiasMaxBytes
inline constexpr uint64_t kLoopAdapterSidecarMaxBytes = uint64_t(1024) << 20; // matches loop_adapter.h kLoopMaxFileBytes
inline constexpr uint64_t kMtpSidecarMaxBytes = uint64_t(4) << 30;            // matches active_config.h kMaxSidecarIdBytes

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
  const StateFd fd(::open(path.c_str(), flags));
  if (!fd.Valid()) {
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

// Sidecar identity value: rejects symlinks (O_NOFOLLOW), non-regular files (S_ISREG), and files above max_bytes.
// Distinguishes empty and unreadable/refused sidecars by failure reason and path hash so distinct unreadable
// paths never collide onto "" or onto each other.
inline std::string SidecarIdentityValue(const std::string& path, uint64_t max_bytes) {
  if (path.empty()) return "empty";
  FileShaError err = FileShaError::kOk;
  int errnum = 0;
  const std::string sha = FileSha256Bounded(path, max_bytes, /*follow_symlinks=*/false, &err, &errnum);
  if (!sha.empty()) return sha;
  const char* reason = "unreadable";
  switch (err) {
    case FileShaError::kSymlink: reason = "symlink"; break;
    case FileShaError::kNotRegular: reason = "not_regular"; break;
    case FileShaError::kTooLarge: reason = "too_large"; break;
    case FileShaError::kReadError: reason = "read_error"; break;
    case FileShaError::kOpenFailed: reason = "open_error"; break;
    case FileShaError::kOk: break;
  }
  return std::string("unreadable:") + reason + ":" + std::to_string(errnum) + ":" + StateSha(path);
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
  return StateSha(text);
}
// Every CRUCIBLE_* switch of this process that can change state bytes (numerics A/Bs, layouts, profiles, unknown names,
// and the exact-speed and diagnostic switches that state_switches.h keeps), the content of an ablation file and of the
// MTP sidecar, and the serve options that change state. A switch that cannot change state bytes is not listed.
inline std::vector<std::string> StateDiskSettings(char** environ_list, int prefill_rows, bool vision) {
  std::vector<std::string> settings;
  for (char** item = environ_list; item && *item; ++item) {
    const std::string entry = *item;
    if (entry.rfind("CRUCIBLE_", 0) != 0) continue;
    if (!StateSwitchInIdentity(std::string_view(entry).substr(0, entry.find('=')))) continue;
    settings.push_back(entry);
    if (entry.rfind("CRUCIBLE_ABLATE=", 0) == 0)
      settings.push_back("ablate_sha256=" + SidecarIdentityValue(entry.substr(16), kAblateSidecarMaxBytes));
    if (entry.rfind("CRUCIBLE_LOOP_ADAPTER=", 0) == 0) {
      const std::string val = entry.substr(22);
      const size_t comma = val.find(',');
      settings.push_back("loop_adapter_sha256=" +
                         SidecarIdentityValue(comma == std::string::npos ? val : val.substr(0, comma),
                                              kLoopAdapterSidecarMaxBytes));
    }
    // The sidecar's content, not only its path: a file that changes in place gives other MTP rows and drafts.
    if (entry.rfind("CRUCIBLE_MTP_SIDECAR=", 0) == 0)
      settings.push_back("mtp_sidecar_sha256=" + SidecarIdentityValue(entry.substr(21), kMtpSidecarMaxBytes));
    if (entry.rfind("CRUCIBLE_ROUTER_BIAS=", 0) == 0)
      settings.push_back("router_bias_sha256=" + SidecarIdentityValue(entry.substr(21), kRouterBiasSidecarMaxBytes));
    // The BF16 n-gram table (102 GB) is too large to hash at each start: size and modification time, as the
    // checkpoint identity names its weight files, plus inode and ctime. touch -r can set the mtime of a
    // same-size replacement back; a rename then gives a new inode and an in-place rewrite a new ctime.
    if (struct stat info{}; entry.rfind("CRUCIBLE_PLE_BF16=", 0) == 0)
      settings.push_back("ple_bf16_file=" + (::stat(entry.substr(18).c_str(), &info) != 0 ? std::string("-") :
                         std::to_string(info.st_size) + ":" + std::to_string(info.st_mtim.tv_sec) + "." +
                         std::to_string(info.st_mtim.tv_nsec) + ":" + std::to_string(info.st_ino) + ":" +
                         std::to_string(info.st_ctim.tv_sec) + "." + std::to_string(info.st_ctim.tv_nsec)));
  }
  settings.push_back("prefill_rows=" + std::to_string(prefill_rows));
  settings.push_back(std::string("vision=") + (vision ? "1" : "0"));
  std::sort(settings.begin(), settings.end());
  return settings;
}

struct StateDiskOptions {
  std::filesystem::path root;  // parent of the identity directories; must be inside $HOME
  std::string identity;        // StateDiskIdentity::sha
  std::string directory;       // StateDiskIdentity::directory
  uint64_t budget = uint64_t(64) << 30;        // bytes of state files on disk, the unheld other folders too
  size_t min_tokens = 16384;                   // smaller states are cheaper to prefill than to write and read
  uint64_t queue_bytes = uint64_t(8) << 30;    // evicted bytes that wait for the writer (held in host memory)
  uint64_t free_reserve = uint64_t(16) << 30;  // filesystem space that a spill always leaves free
  // Folders of other identities (an older epoch, another pack or setting): a rollback finds its states there, so they
  // stay at start while the cap has room. The `budget` covers them: own states plus the other folders stay at or below
  // it, and the other folders leave first, oldest last use first, at start and before a write (TrimOthers). Under the
  // budget, the folder of the previous identity (the other one used last before this start) stays. The other folders
  // leave when their last use is older than keep_other_days, or when together they hold more than keep_other_bytes of
  // state files, oldest first. A folder that a live engine holds is never touched and does not count.
  uint64_t keep_other_bytes = uint64_t(64) << 30;
  double keep_other_days = 7;
  double other_scan_seconds = 60;              // the age of the other folders' byte count while the cap has room
  int io_threads = 8;                          // parallel requests of one read or write (the test machine: 8 reach 6.9 GB/s)
  double stage_seconds = 60;                   // a read state that no request uses within this time leaves memory
  std::function<uint64_t()> free_space;        // tests; default statvfs of the directory
  std::function<void(const std::string&)> log; // default stderr
  std::function<void()> before_write;          // tests: runs on the writer thread before each write
  // The proof of the same-second case (serve --state-disk-write-delay-ms): each write waits this long
  // first, so a returning turn finds its state in the writer queue. 0: no wait (the default).
  unsigned write_delay_ms = 0;
  std::function<void()> before_chunk;          // tests: runs on an I/O thread before each payload chunk
  std::function<void()> before_read;           // tests: runs on the reader thread before each read
  // tests: an errno for the payload pwrite or pread on `buffer` (0: none), as the kernel gives EFAULT for direct I/O
  // on pages that it cannot pin (hipHostMalloc memory on the test machine).
  std::function<int(const void* buffer)> io_fault;
  // SSD wear guard: bytes that the tier may write in one local calendar day, across restarts (the ledger file
  // `write-ledger` in `root`). Above it every spill is refused, stop flushes too. 0: the tier only reads.
  uint64_t write_per_day = uint64_t(300) << 30;
  std::function<std::string()> today;          // tests; default StateToday
  // Block storage. The rows of one block (0: every state is one file), and the
  // snapshot geometry that the plan needs: the fixed-size state before the QSA layers and the stacks after them
  // (BatchDiskTier sets the engine's sizes; another size gives `plan=whole`).
  size_t block_rows = kStateBlockRows;
  uint64_t block_head_bytes = 0, block_tail_bytes = 0;
  bool qsa_pool_bf16 = kQsaPoolBf16;
  int kv_layout = kQsaKvLayoutFp16;
  size_t max_states = 1024;    // state files on disk (each holds a key and logits in the index and on disk)
  size_t keep_superseded = 2;  // older states of one branch that a new state keeps (a rewind restores them)
  // The branch ladder: Prune also keeps, as rungs, the longest older state of each
  // aligned bucket of positions [k w, (k + 1) w). The width w comes from the state's distance d below the new state:
  // ladder_near_band when d < ladder_near, ladder_mid_band when d < ladder_mid, else ladder_far_band. The widths must
  // nest (each divides the next), so the set is stable as the branch grows. A rung is an old state that trunk prunes:
  // it costs no new write. false (the default): the earlier rule (only keep_superseded older
  // states stay) and the earlier evict line.
  bool ladder = false;
  size_t ladder_near = 32768, ladder_near_band = 4096;
  size_t ladder_mid = 131072, ladder_mid_band = 16384;
  size_t ladder_far_band = 65536;
  bool verify_digest = false;  // tests: the reader also checks each block's SHA-256
  // tests: changes the snapshot ranges of each new block's write after the hash (a wrong gather).
  std::function<void(std::vector<StreamRange>&)> write_ranges;
  std::function<void()> after_blocks;  // tests: runs on the writer thread after the new blocks, before the state file
  std::function<void()> after_ledger;  // tests: runs on an I/O thread after a file's ledger line, before the day count
  std::function<void()> after_root_check;  // tests: runs at start after the first root check, before the folders are made
  // NVMe thermal guard: skip background disk spills when the NVMe max sensor reaches thermal_pause_celsius.
  // Reads stay active so serving never stalls; <= 0 disables the guard.
  int thermal_pause_celsius = 0;
  double thermal_poll_seconds = 5.0;
  double thermal_log_seconds = 60.0;
  std::function<std::optional<int>()> nvme_temp_celsius;  // tests; default read-only sysfs hwmon probe
};
// Counts and bytes since the start of this process (refused_daily: spills that the daily write budget refused,
// present: spills of a state whose file is on disk already, so nothing was written).
struct StateDiskStats {
  uint64_t written = 0, refused = 0, reads = 0, failed = 0, evicted = 0;
  uint64_t written_bytes = 0, read_bytes = 0, present = 0, refused_daily = 0, refused_thermal = 0;
  uint64_t lazy_written = 0, lazy_read = 0;  // files written from device rows, and reads of such files
  uint64_t blocks_written = 0, blocks_shared = 0, pruned = 0;
  uint64_t branch_checks = 0;  // branch (prefix) checks under the lock: the eviction work that tests count
};
// Read the highest valid NVMe hwmon temperature (Celsius) under sysfs_root/class/nvme for `controllers` (or all nvme*
// controllers when `controllers` is empty). Strictly read-only, non-privileged, never throws.
inline std::optional<int> ReadNvmeTempFromSysfs(const std::filesystem::path& sysfs_root,
                                                const std::vector<std::string>& controllers = {}) noexcept {
  try {
    std::error_code ec;
    const auto nvme_root = sysfs_root / "class/nvme";
    if (!std::filesystem::is_directory(nvme_root, ec)) return std::nullopt;
    std::vector<std::filesystem::path> dirs;
    if (!controllers.empty()) {
      for (const auto& ctrl : controllers) {
        const auto p = nvme_root / ctrl;
        if (std::filesystem::is_directory(p, ec)) dirs.push_back(p);
      }
    } else {
      for (auto it = std::filesystem::directory_iterator(nvme_root, ec);
           !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.starts_with("nvme") && it->is_directory(ec)) dirs.push_back(it->path());
      }
    }
    std::optional<int> max_c;
    const auto scan_hwmon = [&](const std::filesystem::path& hdir) {
      std::error_code hec;
      for (auto it = std::filesystem::directory_iterator(hdir, hec);
           !hec && it != std::filesystem::directory_iterator(); it.increment(hec)) {
        const std::string name = it->path().filename().string();
        if (!name.starts_with("temp") || !name.ends_with("_input")) continue;
        const StateFd fd(::open(it->path().c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
        if (!fd.Valid()) continue;
        struct stat st{};
        if (::fstat(fd.Get(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        char buf[64]{};
        size_t got = 0;
        bool read_ok = true;
        while (got < sizeof(buf)) {
          const ssize_t n = ::read(fd.Get(), buf + got, sizeof(buf) - got);
          if (n < 0) {
            if (errno == EINTR) continue;
            read_ok = false;
            break;
          }
          if (n == 0) break;
          got += static_cast<size_t>(n);
        }
        if (!read_ok || got == 0) continue;
        size_t i = 0;
        while (i < got && (buf[i] == ' ' || buf[i] == '\t' || buf[i] == '\n' || buf[i] == '\r')) ++i;
        long long millic = 0;
        const auto [ptr, ec_num] = std::from_chars(buf + i, buf + got, millic);
        if (ec_num != std::errc{} || ptr == buf + i || millic <= 0 || millic >= 200000) continue;
        const int c = int(millic / 1000);
        if (!max_c || c > *max_c) max_c = c;
      }
    };
    for (const auto& cdir : dirs) {
      std::error_code cec;
      for (auto it = std::filesystem::directory_iterator(cdir, cec);
           !cec && it != std::filesystem::directory_iterator(); it.increment(cec)) {
        const std::string name = it->path().filename().string();
        if (name == "hwmon" && it->is_directory(cec)) {
          std::error_code sec;
          for (auto sit = std::filesystem::directory_iterator(it->path(), sec);
               !sec && sit != std::filesystem::directory_iterator(); sit.increment(sec))
            if (sit->path().filename().string().starts_with("hwmon") && sit->is_directory(sec)) scan_hwmon(sit->path());
        } else if (name.starts_with("hwmon") && it->is_directory(cec)) {
          scan_hwmon(it->path());
        }
      }
    }
    return max_c;
  } catch (...) {
    return std::nullopt;
  }
}
// Resolve backing NVMe controller(s) for `dir` via /sys/dev/block/<maj>:<min>.
// Sets `confirmed_non_nvme = true` when the backing block device resolves cleanly and has no NVMe
// controller (e.g. SATA/USB), so callers avoid false-positiving on an unrelated hot NVMe drive.
inline std::optional<int> ReadNvmeTempCelsiusImpl(const std::filesystem::path& dir,
                                                  const std::filesystem::path& sysfs_root,
                                                  bool& confirmed_non_nvme) noexcept {
  confirmed_non_nvme = false;
  try {
    std::vector<std::string> controllers;
    bool resolved_block_dev = false;
    struct stat info{};
    if (::stat(dir.c_str(), &info) == 0 && major(info.st_dev) != 0) {
      std::error_code ec;
      const auto link = sysfs_root / "dev/block" /
                        (std::to_string(major(info.st_dev)) + ":" + std::to_string(minor(info.st_dev)));
      const auto real = std::filesystem::canonical(link, ec);
      if (!ec) {
        resolved_block_dev = true;
        std::set<std::string> seen;
        std::deque<std::pair<std::string, int>> queue;
        const auto enqueue_slaves = [&](const std::filesystem::path& slaves_dir, int next_depth) {
          std::error_code sec;
          if (!std::filesystem::is_directory(slaves_dir, sec)) return;
          for (auto it = std::filesystem::directory_iterator(slaves_dir, sec);
               !sec && it != std::filesystem::directory_iterator(); it.increment(sec))
            queue.emplace_back(it->path().filename().string(), next_depth);
        };
        queue.emplace_back(real.filename().string(), 0);
        // For partitions on MD/DM (e.g. md0p1, dm-0p1), slaves live under the parent whole-disk sysfs node.
        const auto parent_name = real.parent_path().filename().string();
        if (!parent_name.empty() && parent_name != "block") queue.emplace_back(parent_name, 0);
        while (!queue.empty()) {
          auto [blk, depth] = std::move(queue.front());
          queue.pop_front();
          if (blk.empty() || depth > 8 || !seen.insert(blk).second) continue;
          if (const std::string ctrl = NvmeControllerName(blk); !ctrl.empty()) {
            if (std::find(controllers.begin(), controllers.end(), ctrl) == controllers.end())
              controllers.push_back(ctrl);
            continue;
          }
          enqueue_slaves(sysfs_root / "class/block" / blk / "slaves", depth + 1);
        }
      }
    }
    if (resolved_block_dev && controllers.empty()) {
      confirmed_non_nvme = true;
      return std::nullopt;
    }
    return ReadNvmeTempFromSysfs(sysfs_root, controllers);
  } catch (...) {
    return std::nullopt;
  }
}
inline std::optional<int> ReadNvmeTempCelsius(const std::filesystem::path& dir,
                                              const std::filesystem::path& sysfs_root = "/sys") noexcept {
  bool confirmed_non_nvme = false;
  return ReadNvmeTempCelsiusImpl(dir, sysfs_root, confirmed_non_nvme);
}
// Gate variant: confirmed non-NVMe storage returns 0 C (never trips a positive threshold);
// NVMe or unresolved storage with an unreadable sensor returns nullopt so the opt-in gate fails closed.
inline std::optional<int> ReadNvmeTempCelsiusForGate(const std::filesystem::path& dir,
                                                     const std::filesystem::path& sysfs_root = "/sys") noexcept {
  bool confirmed_non_nvme = false;
  const auto temp = ReadNvmeTempCelsiusImpl(dir, sysfs_root, confirmed_non_nvme);
  if (confirmed_non_nvme) return 0;
  return temp;
}
// The local calendar day, as YYYY-MM-DD.
inline std::string StateToday() {
  const std::time_t now = std::time(nullptr);
  std::tm local{};
  localtime_r(&now, &local);
  char text[16];
  std::strftime(text, sizeof text, "%F", &local);
  return text;
}
inline double StateNow() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// An aligned 8 MiB buffer for each payload chunk of a direct write or read (allocated on first use).
class StateBounce {
 public:
  uint8_t* Get() {
    if (!data_) data_.reset(static_cast<uint8_t*>(std::aligned_alloc(kStateAlign, SnapshotChunkPool::kChunkBytes)));
    if (!data_) throw std::bad_alloc();
    return data_.get();
  }
 private:
  struct Free { void operator()(uint8_t* p) const { std::free(p); } };
  std::unique_ptr<uint8_t, Free> data_;
};
inline int StateWriteAll(int fd, const uint8_t* p, size_t n, uint64_t offset) {
  while (n) {
    const ssize_t done = ::pwrite(fd, p, n, off_t(offset));
    if (done < 0 && errno == EINTR) continue;
    if (done <= 0) return done < 0 ? errno : EIO;
    p += done, n -= size_t(done), offset += uint64_t(done);
  }
  return 0;
}
inline int StateReadAll(int fd, uint8_t* p, size_t n, uint64_t offset) {
  while (n) {
    const ssize_t done = ::pread(fd, p, n, off_t(offset));
    if (done < 0 && errno == EINTR) continue;
    if (done <= 0) return done < 0 ? errno : EIO;
    p += done, n -= size_t(done), offset += uint64_t(done);
  }
  return 0;
}
// The regular file `name` of this user in the open folder `dir`. The open follows no link and never waits for the other
// end of a pipe. Invalid with errno: ELOOP for a link, EPERM for another kind of file or another user's file, or
// another open error.
inline StateFd StateOpenAt(int dir, const std::string& name, int flags) {
  StateFd fd(::openat(dir, name.c_str(), flags | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0600));
  if (!fd.Valid()) return fd;
  struct stat info{};
  if (::fstat(fd.Get(), &info) == 0 && S_ISREG(info.st_mode) && info.st_uid == ::geteuid()) return fd;
  fd = StateFd();
  errno = EPERM;
  return fd;
}
// O_DIRECT where the filesystem supports it: page cache copies would double the memory traffic. Payload I/O uses only
// StateBounce buffers (malloc pages), never the pinned chunks.
inline StateFd StateOpen(int dir, const std::string& name, int flags) {
  StateFd fd = StateOpenAt(dir, name, flags | O_DIRECT);
  return fd.Valid() || errno != EINVAL ? std::move(fd) : StateOpenAt(dir, name, flags);
}
// The errno of an open says that the name holds no file of the tier: nothing, a link, or a pipe, a socket or a folder.
inline bool StateFileGone(int error) {
  return error == ENOENT || error == ELOOP || error == EPERM || error == ENXIO;
}
// A new file at a temporary name in the folder `dir`. It leaves with this object unless Publish gave it its name, also
// when an exception ends the write.
class StateTempFile {
 public:
  StateTempFile(int dir, std::string name) : dir_(dir), name_(std::move(name)) {
    fd_ = StateOpen(dir_, name_, O_WRONLY | O_CREAT | O_EXCL);
    error_ = fd_.Valid() ? 0 : errno;
    made_ = fd_.Valid();
  }
  StateTempFile(const StateTempFile&) = delete;
  StateTempFile& operator=(const StateTempFile&) = delete;
  ~StateTempFile() { if (made_) ::unlinkat(dir_, name_.c_str(), 0); }
  int Error() const { return error_; }  // the errno of the open, or 0
  int Get() const { return fd_.Get(); }
  // Syncs and closes the file and gives it its name. Returns 0 or the errno.
  int Publish(const std::string& name) {
    if (::fsync(fd_.Get()) != 0) return errno;
    fd_ = StateFd();
    if (::renameat(dir_, name_.c_str(), dir_, name.c_str()) != 0) return errno;
    made_ = false;
    return 0;
  }

 private:
  const int dir_;
  const std::string name_;
  StateFd fd_;
  int error_ = 0;
  bool made_ = false;
};
// a + b, or UINT64_MAX when the sum does not fit.
constexpr uint64_t StateBytesAdd(uint64_t a, uint64_t b) { return b > UINT64_MAX - a ? UINT64_MAX : a + b; }
// The reason of a failed write step: "full", or "io errno=N" (the number only, for diagnosis).
inline std::string StateIoReason(int error) {
  return error == ENOSPC || error == EDQUOT ? "full" : "io errno=" + std::to_string(error);
}
constexpr int kStateErrnoMax = 4095;  // the largest errno of a Linux system call (MAX_ERRNO)
// The reason word of the exception that a catch block handles now. An exception that leaves a thread ends the process, so
// the threads of the tier turn each one into a refused write or a failed read. Each word fits in the string object (15
// characters), so it needs no heap memory: a second std::bad_alloc in the catch block would leave the thread.
inline std::string StateFaultReason() noexcept {
  try {
    throw;
  } catch (const std::bad_alloc&) {
    return "memory";
  } catch (const SnapshotLost&) {
    return "lost";
  } catch (const std::system_error& error) {
    const auto& category = error.code().category();
    const int value = error.code().value();
    const bool is_errno = (category == std::generic_category() || category == std::system_category()) && value > 0 &&
                          value <= kStateErrnoMax;
    return is_errno ? StateIoReason(value) : "fault";
  } catch (...) {
    return "fault";
  }
}
// Starts one more thread. False when the system has no room for it (EAGAIN, no memory). A template: a std::function of
// `run` would take its memory in the caller, before the try.
template<class Run>
bool StateStartThread(std::vector<std::thread>& pool, const Run& run) {
  try {
    pool.emplace_back(run);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}
// Runs io(index, bounce) for every index on up to `threads` threads; returns the first error ("" when all pass). This
// thread takes part, so the work ends also when no other thread can start.
inline std::string StateParallel(size_t count, int threads, const std::function<std::string(size_t, StateBounce&)>& io) {
  std::atomic<size_t> next = 0;
  std::mutex mutex;
  std::string error;
  const auto run = [&] {
    StateBounce bounce;
    for (size_t index; (index = next++) < count;) {
      {
        std::lock_guard lock(mutex);
        if (!error.empty()) return;
      }
      std::string failed;
      try {
        failed = io(index, bounce);
      } catch (...) {
        failed = StateFaultReason();
      }
      if (failed.empty()) continue;
      std::lock_guard lock(mutex);
      if (error.empty()) error = std::move(failed);
      return;
    }
  };
  {
    struct Pool {
      std::vector<std::thread> threads;
      ~Pool() { for (auto& thread : threads) thread.join(); }
    } pool;
    const size_t wanted = std::min(size_t(std::max(threads, 1)), count);
    while (pool.threads.size() + 1 < wanted && StateStartThread(pool.threads, run)) continue;
    run();
  }
  return error;
}

// The KV layout of a snapshot's K and V rows (0 when the type has no layout field).
template<class T> int SnapshotKvLayout(const T& t) {
  if constexpr (requires { t.kv_layout; }) return int(t.kv_layout);
  else return 0;
}
// The KV code and layout of this process, as the state identity holds them ("code.layout"):
// "0.0" for FP16 (512/512 B/head), "1.1" for Q8_0-g32 (272/272 B/head), "1.5" for hybrid Q8_0-g32 K / Q4_1-g32 V (272/160 B/head).
inline std::string StateKvCode(int kv_layout = kQsaKvLayoutFp16) {
  if (kv_layout == kQsaKvLayoutFp16) return "0.0";
  if (kv_layout == kQsaKvLayoutQ8) return "1.1";
  if (kv_layout == kQsaKvLayoutQ8Q4_1) return "1.5";
  throw std::invalid_argument("unknown KV layout for StateKvCode");
}

}  // namespace crucible
