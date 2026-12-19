// Bounded async SSD spill store and NVMe Sensor 2 thermal monitor for unified paged KV eviction.
// All directory and file I/O uses O_NOFOLLOW | O_CLOEXEC, atomic temp-file renames, and SHA-256 verification.
#pragma once

#include "kv_page_pool.h"
#include "sha256.h"
#include "state_private_dir.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace crucible::nemochonk {

// Reads live NVMe Sensor 2 temperature in Celsius from /sys/class/hwmon with a 0.5 s cache TTL.
// Returns +inf (fail-closed -> DropThermal) if an NVMe sensor exists and fails to read; returns
// nominal 40.0 C if the host exposes no NVMe hwmon device.
class NvmeThermalReader {
 public:
  double ReadCelsius() {
    std::lock_guard<std::mutex> lock(mu_);
    if (override_c_.has_value()) return *override_c_;
    const auto now = std::chrono::steady_clock::now();
    if (has_sample_ && std::chrono::duration<double>(now - last_sample_).count() < 0.5) {
      return last_temp_c_;
    }
    last_sample_ = now;
    has_sample_ = true;
    last_temp_c_ = ProbeSysfs();
    return last_temp_c_;
  }

  void SetOverride(std::optional<double> temp_c) {
    std::lock_guard<std::mutex> lock(mu_);
    override_c_ = temp_c;
  }

 private:
  static std::string Trim(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    return s.substr(i);
  }

  static std::optional<std::string> ReadSmallFile(const std::filesystem::path& p) {
    std::ifstream f(p);
    if (!f) return std::nullopt;
    std::string line;
    std::getline(f, line);
    return Trim(std::move(line));
  }

  static double ProbeSysfs() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path root("/sys/class/hwmon");
    if (!fs::exists(root, ec)) return 40.0;
    bool found_nvme = false;
    bool read_any = false;
    bool found_sensor2 = false;
    double sensor2_max = -std::numeric_limits<double>::infinity();
    double fallback_max = -std::numeric_limits<double>::infinity();

    for (const auto& entry : fs::directory_iterator(root, ec)) {
      if (ec) break;
      const auto name = ReadSmallFile(entry.path() / "name");
      if (!name || *name != "nvme") continue;
      found_nvme = true;
      for (int idx = 1; idx <= 16; ++idx) {
        const fs::path input_path = entry.path() / ("temp" + std::to_string(idx) + "_input");
        if (!fs::exists(input_path, ec)) continue;
        const auto raw = ReadSmallFile(input_path);
        if (!raw || raw->empty()) continue;
        try {
          const double temp_c = std::stod(*raw) / 1000.0;
          if (!std::isfinite(temp_c)) continue;
          read_any = true;
          fallback_max = std::max(fallback_max, temp_c);
          const auto label = ReadSmallFile(entry.path() / ("temp" + std::to_string(idx) + "_label"));
          if (label && (*label == "Sensor 2" || *label == "sensor 2")) {
            found_sensor2 = true;
            sensor2_max = std::max(sensor2_max, temp_c);
          }
        } catch (...) {
          continue;
        }
      }
    }
    if (!found_nvme) return 40.0;
    if (!read_any) return std::numeric_limits<double>::infinity();
    return found_sensor2 ? sensor2_max : fallback_max;
  }

  std::mutex mu_;
  std::optional<double> override_c_;
  std::chrono::steady_clock::time_point last_sample_{};
  bool has_sample_ = false;
  double last_temp_c_ = 40.0;
};

struct SpillStoreConfig {
  std::string state_dir;
  uint64_t max_disk_bytes = uint64_t(64) << 30;
  uint32_t write_delay_ms = 0;
  uint64_t page_payload_bytes = crucible::kNemoPagePayloadBytes;
};

struct CompletedSpill {
  int32_t page_id = kInvalidPageId;
  bool succeeded = false;
};

// Asynchronous bounded SSD spill writer and verified reader for 64-token KV pages and GDP checkpoints.
class KvPageSpillStore {
 public:
  explicit KvPageSpillStore(SpillStoreConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.state_dir.empty()) throw std::invalid_argument("KvPageSpillStore state_dir is empty");
    if (cfg_.page_payload_bytes == 0) throw std::invalid_argument("KvPageSpillStore page_payload_bytes is zero");
    const std::filesystem::path base = std::filesystem::path(cfg_.state_dir);
    auto opened = OpenPrivateDirectory(base, PrivateDirRule::Process(), /*make=*/true);
    if (!opened.Ok()) throw std::runtime_error("KvPageSpillStore: " + opened.message);
    root_fd_ = std::move(opened.fd);

    constexpr char kSubdir[] = "kv_pages_v1";
    if (::mkdirat(root_fd_.Get(), kSubdir, 0700) != 0 && errno != EEXIST) {
      throw std::runtime_error("KvPageSpillStore: cannot create kv_pages_v1");
    }
    const int sub_fd = ::openat(root_fd_.Get(), kSubdir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (sub_fd < 0) throw std::runtime_error("KvPageSpillStore: cannot open kv_pages_v1");
    dir_fd_ = StateFd(sub_fd);
    struct stat st{};
    if (::fstat(dir_fd_.Get(), &st) != 0 || st.st_uid != ::geteuid()) {
      throw std::runtime_error("KvPageSpillStore: kv_pages_v1 ownership check failed");
    }
    if ((st.st_mode & 07777) != 0700) {
      if (::fchmod(dir_fd_.Get(), 0700) != 0) {
        throw std::runtime_error("KvPageSpillStore: cannot chmod 0700 on kv_pages_v1");
      }
    }
    ScanExistingFiles();
    worker_ = std::thread([this] { WorkerLoop(); });
  }

  ~KvPageSpillStore() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  KvPageSpillStore(const KvPageSpillStore&) = delete;
  KvPageSpillStore& operator=(const KvPageSpillStore&) = delete;

  static std::string PageFileStem(const PageKey& key) {
    static constexpr char kTag[] = "crucible-kv-spill-file-v1";
    Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
    sha.Update(key.tenant.data(), key.tenant.size());
    sha.Update(key.prefix_block_hash.data(), key.prefix_block_hash.size());
    sha.Update(key.image_digest.data(), key.image_digest.size());
    return sha.HexDigest();
  }

  // Enqueues an async write of `payload` (copied on host) for `page_id` and `key`.
  void EnqueueSpill(int32_t page_id, const PageKey& key, std::vector<uint8_t> payload) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      queue_.push_back(SpillJob{page_id, key, std::move(payload)});
    }
    cv_.notify_one();
  }

  // Drains finished async spills in O(1) without blocking.
  std::vector<CompletedSpill> DrainCompleted() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<CompletedSpill> out;
    out.swap(completed_);
    return out;
  }

  // Waits until all queued async writes finish (used on clean shutdown and deterministic tests).
  void Flush() {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return queue_.empty() && !writing_; });
  }

  bool HasPage(const PageKey& key) {
    const std::string name = PageFileStem(key) + ".kvp";
    std::lock_guard<std::mutex> lock(disk_mu_);
    return disk_map_.contains(name);
  }

  // Reads and verifies a spilled KV page from SSD into `dst` (size `dst_bytes`).
  // Corrupt or mismatched files are deleted safely and reported as a miss.
  bool TryReloadPage(const PageKey& key, uint8_t* dst, size_t dst_bytes) {
    if (!dst || dst_bytes != cfg_.page_payload_bytes) return false;
    const std::string name = PageFileStem(key) + ".kvp";
    {
      std::lock_guard<std::mutex> lock(disk_mu_);
      if (!disk_map_.contains(name)) return false;
    }
    const size_t total = kHeaderBytes + dst_bytes + kDigestBytes;
    std::vector<uint8_t> buf(total);
    if (!ReadVerifiedFile(name, kKvMagic, key, dst_bytes, buf)) {
      RemoveDiskEntry(name);
      return false;
    }
    std::memcpy(dst, buf.data() + kHeaderBytes, dst_bytes);
    TouchDiskEntry(name);
    return true;
  }

  // Persists an O(1) GDP checkpoint alongside a prefix node key (best-effort, bounded by max_disk_bytes).
  bool WriteGdpCheckpoint(const PageKey& key, std::span<const uint8_t> payload) {
    if (payload.empty()) return false;
    const std::string name = PageFileStem(key) + ".gdp";
    return WriteVerifiedFile(name, kGdpMagic, key, payload.data(), payload.size());
  }

  bool TryReloadGdpCheckpoint(const PageKey& key, std::vector<uint8_t>& out, size_t expected_bytes) {
    const std::string name = PageFileStem(key) + ".gdp";
    {
      std::lock_guard<std::mutex> lock(disk_mu_);
      if (!disk_map_.contains(name)) return false;
    }
    std::vector<uint8_t> buf(kHeaderBytes + expected_bytes + kDigestBytes);
    if (!ReadVerifiedFile(name, kGdpMagic, key, expected_bytes, buf)) {
      RemoveDiskEntry(name);
      return false;
    }
    out.assign(buf.begin() + static_cast<std::ptrdiff_t>(kHeaderBytes),
               buf.begin() + static_cast<std::ptrdiff_t>(kHeaderBytes + expected_bytes));
    TouchDiskEntry(name);
    return true;
  }

  uint64_t DiskUsedBytes() {
    std::lock_guard<std::mutex> lock(disk_mu_);
    return disk_used_bytes_;
  }

  size_t DiskFileCount() {
    std::lock_guard<std::mutex> lock(disk_mu_);
    return disk_map_.size();
  }

 private:
  static constexpr char kKvMagic[8] = {'C', 'R', 'K', 'V', 'P', '0', '0', '1'};
  static constexpr char kGdpMagic[8] = {'C', 'R', 'G', 'D', 'P', '0', '0', '1'};
  static constexpr size_t kHeaderBytes = 8 + 4 + 4 + 32 + 32 + 32;  // 112 bytes
  static constexpr size_t kDigestBytes = 32;

  struct SpillJob {
    int32_t page_id = kInvalidPageId;
    PageKey key{};
    std::vector<uint8_t> payload;
  };

  struct DiskEntry {
    std::string name;
    uint64_t bytes = 0;
  };

  static bool WriteAll(int fd, const uint8_t* data, size_t bytes) {
    size_t off = 0;
    while (off < bytes) {
      const ssize_t n = ::write(fd, data + off, bytes - off);
      if (n < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (n == 0) return false;
      off += static_cast<size_t>(n);
    }
    return true;
  }

  static bool ReadAll(int fd, uint8_t* data, size_t bytes) {
    size_t off = 0;
    while (off < bytes) {
      const ssize_t n = ::read(fd, data + off, bytes - off);
      if (n < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (n == 0) return false;
      off += static_cast<size_t>(n);
    }
    return true;
  }

  static void PutU32(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xffu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xffu);
  }

  static uint32_t GetU32(const uint8_t* src) {
    return uint32_t(src[0]) | (uint32_t(src[1]) << 8) | (uint32_t(src[2]) << 16) | (uint32_t(src[3]) << 24);
  }

  void ScanExistingFiles() {
    const int dup_fd = ::dup(dir_fd_.Get());
    if (dup_fd < 0) return;
    DIR* dir = ::fdopendir(dup_fd);
    if (!dir) {
      ::close(dup_fd);
      return;
    }
    while (struct dirent* ent = ::readdir(dir)) {
      const std::string name(ent->d_name);
      if (name == "." || name == "..") continue;
      if (name.find(".tmp.") != std::string::npos) {
        ::unlinkat(dir_fd_.Get(), name.c_str(), 0);
        continue;
      }
      if (!name.ends_with(".kvp") && !name.ends_with(".gdp")) continue;
      struct stat st{};
      if (::fstatat(dir_fd_.Get(), name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode)) continue;
      const uint64_t bytes = static_cast<uint64_t>(std::max<off_t>(0, st.st_size));
      disk_lru_.push_back(DiskEntry{name, bytes});
      disk_map_[name] = std::prev(disk_lru_.end());
      disk_used_bytes_ += bytes;
    }
    ::closedir(dir);
    EnforceDiskCapLocked(0);
  }

  void EnforceDiskCapLocked(uint64_t incoming) {
    while (!disk_lru_.empty() &&
           (cfg_.max_disk_bytes < incoming || disk_used_bytes_ > cfg_.max_disk_bytes - incoming)) {
      const DiskEntry victim = disk_lru_.front();
      disk_lru_.pop_front();
      disk_map_.erase(victim.name);
      disk_used_bytes_ = disk_used_bytes_ >= victim.bytes ? disk_used_bytes_ - victim.bytes : 0;
      ::unlinkat(dir_fd_.Get(), victim.name.c_str(), 0);
    }
  }

  void RecordDiskEntry(const std::string& name, uint64_t bytes) {
    std::lock_guard<std::mutex> lock(disk_mu_);
    if (auto it = disk_map_.find(name); it != disk_map_.end()) {
      disk_used_bytes_ = disk_used_bytes_ >= it->second->bytes ? disk_used_bytes_ - it->second->bytes : 0;
      disk_lru_.erase(it->second);
      disk_map_.erase(it);
    }
    EnforceDiskCapLocked(bytes);
    disk_lru_.push_back(DiskEntry{name, bytes});
    disk_map_[name] = std::prev(disk_lru_.end());
    disk_used_bytes_ += bytes;
  }

  void TouchDiskEntry(const std::string& name) {
    std::lock_guard<std::mutex> lock(disk_mu_);
    if (auto it = disk_map_.find(name); it != disk_map_.end()) {
      disk_lru_.splice(disk_lru_.end(), disk_lru_, it->second);
    }
  }

  void RemoveDiskEntry(const std::string& name) {
    std::lock_guard<std::mutex> lock(disk_mu_);
    if (auto it = disk_map_.find(name); it != disk_map_.end()) {
      disk_used_bytes_ = disk_used_bytes_ >= it->second->bytes ? disk_used_bytes_ - it->second->bytes : 0;
      disk_lru_.erase(it->second);
      disk_map_.erase(it);
    }
    ::unlinkat(dir_fd_.Get(), name.c_str(), 0);
  }

  bool WriteVerifiedFile(const std::string& name, const char magic[8], const PageKey& key,
                         const uint8_t* payload, size_t payload_bytes) {
    const uint64_t total_bytes = kHeaderBytes + payload_bytes + kDigestBytes;
    if (total_bytes > cfg_.max_disk_bytes || payload_bytes > std::numeric_limits<uint32_t>::max()) return false;

    std::array<uint8_t, kHeaderBytes> hdr{};
    std::memcpy(hdr.data(), magic, 8);
    PutU32(hdr.data() + 8, static_cast<uint32_t>(payload_bytes));
    PutU32(hdr.data() + 12, 0u);
    std::memcpy(hdr.data() + 16, key.tenant.data(), 32);
    std::memcpy(hdr.data() + 48, key.prefix_block_hash.data(), 32);
    std::memcpy(hdr.data() + 80, key.image_digest.data(), 32);

    Sha256 sha;
    sha.Update(hdr.data(), hdr.size());
    sha.Update(payload, payload_bytes);
    const auto digest = sha.Digest();

    const uint64_t seq = tmp_seq_.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_name = name + ".tmp." + std::to_string(seq);
    const int fd = ::openat(dir_fd_.Get(), tmp_name.c_str(),
                            O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    bool ok = WriteAll(fd, hdr.data(), hdr.size()) && WriteAll(fd, payload, payload_bytes) &&
              WriteAll(fd, digest.data(), digest.size());
    if (::close(fd) != 0) ok = false;
    if (!ok) {
      ::unlinkat(dir_fd_.Get(), tmp_name.c_str(), 0);
      return false;
    }
    if (::renameat(dir_fd_.Get(), tmp_name.c_str(), dir_fd_.Get(), name.c_str()) != 0) {
      ::unlinkat(dir_fd_.Get(), tmp_name.c_str(), 0);
      return false;
    }
    RecordDiskEntry(name, total_bytes);
    return true;
  }

  bool ReadVerifiedFile(const std::string& name, const char magic[8], const PageKey& expected_key,
                        size_t expected_payload_bytes, std::vector<uint8_t>& buf) {
    const int fd = ::openat(dir_fd_.Get(), name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return false;
    StateFd owned(fd);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        static_cast<uint64_t>(st.st_size) != buf.size()) {
      return false;
    }
    if (!ReadAll(fd, buf.data(), buf.size())) return false;
    if (std::memcmp(buf.data(), magic, 8) != 0) return false;
    if (GetU32(buf.data() + 8) != expected_payload_bytes) return false;
    if (std::memcmp(buf.data() + 16, expected_key.tenant.data(), 32) != 0 ||
        std::memcmp(buf.data() + 48, expected_key.prefix_block_hash.data(), 32) != 0 ||
        std::memcmp(buf.data() + 80, expected_key.image_digest.data(), 32) != 0) {
      return false;
    }
    Sha256 sha;
    sha.Update(buf.data(), kHeaderBytes + expected_payload_bytes);
    const auto digest = sha.Digest();
    return std::memcmp(digest.data(), buf.data() + kHeaderBytes + expected_payload_bytes, kDigestBytes) == 0;
  }

  void WorkerLoop() {
    for (;;) {
      SpillJob job;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty()) return;
        job = std::move(queue_.front());
        queue_.pop_front();
        writing_ = true;
      }
      if (cfg_.write_delay_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.write_delay_ms));
      }
      const std::string name = PageFileStem(job.key) + ".kvp";
      const bool ok = WriteVerifiedFile(name, kKvMagic, job.key, job.payload.data(), job.payload.size());
      {
        std::lock_guard<std::mutex> lock(mu_);
        completed_.push_back(CompletedSpill{job.page_id, ok});
        writing_ = false;
      }
      done_cv_.notify_all();
    }
  }

  SpillStoreConfig cfg_;
  StateFd root_fd_;
  StateFd dir_fd_;
  std::atomic<uint64_t> tmp_seq_{1};

  std::mutex disk_mu_;
  std::list<DiskEntry> disk_lru_;
  std::unordered_map<std::string, std::list<DiskEntry>::iterator> disk_map_;
  uint64_t disk_used_bytes_ = 0;

  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::deque<SpillJob> queue_;
  std::vector<CompletedSpill> completed_;
  bool writing_ = false;
  bool stop_ = false;
  std::thread worker_;
};

}  // namespace crucible::nemochonk
