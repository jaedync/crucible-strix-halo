// NVMe Sensor 2 thermal reader for the write gate of the paged KV spill store.
#pragma once

#include "kv_spill_storage.h"
#include "state_private_dir.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace crucible::nemochonk {

// Non-blocking bounded read for /proc and /sys pseudo-files (allows sysfs symlinks, rejects FIFOs/dirs).
inline std::optional<std::string> ReadBoundedPseudoFile(const std::filesystem::path& path,
                                                        size_t max_bytes = 4096) noexcept {
  try {
    const StateFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
    if (!fd.Valid()) return std::nullopt;
    struct stat st{};
    if (::fstat(fd.Get(), &st) != 0 || !S_ISREG(st.st_mode)) return std::nullopt;
    std::string out;
    out.reserve(std::min<size_t>(max_bytes, 256));
    std::array<char, 512> buf{};
    while (out.size() < max_bytes) {
      const size_t want = std::min(buf.size(), max_bytes - out.size());
      const ssize_t n = ::read(fd.Get(), buf.data(), want);
      if (n < 0) {
        if (errno == EINTR) continue;
        return std::nullopt;
      }
      if (n == 0) break;
      out.append(buf.data(), static_cast<size_t>(n));
    }
    return out;
  } catch (...) {
    return std::nullopt;
  }
}

// The hottest Sensor 2 on the spill path governs writes. Unknown topology and unconfigured
// readers retain the host scan; confirmed non-NVMe storage needs no SMART commands.
//
// Readers never touch sysfs. A temp*_input read on an NVMe hwmon device issues a SMART admin
// command to the drive and can block for milliseconds. When each decode step probed it on the GPU
// submission thread, gpu_busy fell to 57% (issue #168). So the sensor paths are resolved once, a
// background sampler thread refreshes them, and CachedCelsius() is one atomic load.
class NvmeThermalReader {
 public:
  NvmeThermalReader() = default;
  NvmeThermalReader(const NvmeThermalReader&) = delete;
  NvmeThermalReader& operator=(const NvmeThermalReader&) = delete;
  ~NvmeThermalReader() { StopSampler(); }

  // Startup only, serialized with StartSampler and StopSampler. A nominal value has no expiry.
  void Configure(const std::filesystem::path& state_dir, const std::filesystem::path& sys = "/sys",
                 const std::filesystem::path& proc = "/proc",
                 spill_storage::Resolver::DeviceCount count = spill_storage::BtrfsDeviceCount) {
    StopSampler();
    std::lock_guard<std::mutex> lock(probe_mu_);
    target_ = spill_storage::Resolver(sys, proc, spill_storage::ListZpool, count).Resolve(state_dir);
    hwmon_root_ = sys / "class/hwmon";
    layout_.reset();
    max_devices_seen_ = 0;
    sensor2_controllers_seen_.clear();
    published_c_.store(GateApplicable() ? std::numeric_limits<double>::infinity() : 40.0, std::memory_order_relaxed);
    published_at_ns_.store(0, std::memory_order_release);
  }

  bool SamplerRunningForTest() const { return sampler_.joinable(); }

  // The last published reading, or the override. Safe on any thread; does no I/O. A reading older
  // than the maximum age (a stalled sampler, a sysfs read that hangs) reads as +inf: fail closed.
  double CachedCelsius() const noexcept {
    if (has_override_.load(std::memory_order_acquire)) return override_c_.load(std::memory_order_relaxed);
    const int64_t at = published_at_ns_.load(std::memory_order_acquire);
    const double temp_c = published_c_.load(std::memory_order_relaxed);
    if (at != 0 && SteadyNs() - at > max_age_ns_.load(std::memory_order_relaxed)) {
      return std::numeric_limits<double>::infinity();
    }
    return temp_c;
  }

  // Probes sysfs on the calling thread and publishes the result. Call it at startup or from the
  // sampler thread, never from the decode path.
  double RefreshNow() {
    std::lock_guard<std::mutex> lock(probe_mu_);
    return RefreshLocked();
  }

  // Publishes a first reading synchronously, then refreshes it on a background thread.
  void StartSampler() {
    if (sampler_.joinable()) return;
    sampler_requested_ = true;
    {
      std::lock_guard<std::mutex> lock(probe_mu_);
      if (!GateApplicable()) return;
      RefreshLocked();
    }
    {
      std::lock_guard<std::mutex> lock(stop_mu_);
      stop_ = false;
    }
    sampler_ = std::thread([this] { SamplerLoop(); });
  }

  void StopSampler() {
    sampler_requested_ = false;
    {
      std::lock_guard<std::mutex> lock(stop_mu_);
      stop_ = true;
    }
    stop_cv_.notify_all();
    if (sampler_.joinable()) sampler_.join();
  }

  void SetOverride(std::optional<double> temp_c) {
    if (temp_c.has_value()) override_c_.store(*temp_c, std::memory_order_relaxed);
    has_override_.store(temp_c.has_value(), std::memory_order_release);
  }

  void SetHwmonRootForTest(std::filesystem::path root) {
    {
      std::lock_guard<std::mutex> lock(probe_mu_);
      // A standalone fixture replaces the host topology, including a test directory on tmpfs.
      target_.reset();
      hwmon_root_ = std::move(root);
      layout_.reset();
      max_devices_seen_ = 0;
      sensor2_controllers_seen_.clear();
    }
    if (sampler_requested_) StartSampler();
  }

  void SetMaxReadingAgeForTest(std::chrono::milliseconds age) {
    max_age_ns_.store(std::chrono::duration_cast<std::chrono::nanoseconds>(age).count(), std::memory_order_relaxed);
  }

  void SetSamplePeriodForTest(std::chrono::milliseconds period) {
    {
      std::lock_guard<std::mutex> lock(stop_mu_);
      period_ = period;
    }
    stop_cv_.notify_all();
  }

  // Sysfs probes run on the calling thread. Tests use it to prove the decode thread does none.
  static uint64_t SysfsProbesOnThisThread() noexcept { return ThreadProbes(); }

  // One full probe: resolve the sensor paths, then read them.
  static double ProbeSysfs(const std::filesystem::path& root = "/sys/class/hwmon") {
    return ReadLayout(ResolveLayout(root));
  }

 private:
  bool GateApplicable() const { return !target_ || !target_->empty(); }

  struct Sensor {
    std::filesystem::path input;
    bool sensor2 = false;
    std::filesystem::path label;
  };
  struct Device {
    std::filesystem::path hwmon;
    std::string controller;
    std::vector<Sensor> sensors;
    bool has_sensor2_label = false;
    bool sensor2_input_missing = false;
  };
  struct Layout {
    bool failed = false;  // enumeration failed: read as +inf
    bool found_nvme = false;
    std::vector<Device> devices;
  };

  static uint64_t& ThreadProbes() noexcept {
    thread_local uint64_t probes = 0;
    return probes;
  }

  // Scans the hwmon root once: name files, labels and which temp*_input files exist.
  static Layout ResolveLayout(const std::filesystem::path& root, const spill_storage::BackingTarget& target = std::nullopt) {
    namespace fs = std::filesystem;
    ++ThreadProbes();
    Layout layout;
    std::error_code root_ec;
    if (!fs::exists(root, root_ec)) {
      layout.failed = target.has_value() || static_cast<bool>(root_ec);
      return layout;
    }
    std::error_code dir_ec;
    fs::directory_iterator it(root, dir_ec);
    if (dir_ec) {
      layout.failed = true;
      return layout;
    }
    spill_storage::Controllers found;
    const fs::directory_iterator end;
    for (; it != end; it.increment(dir_ec)) {
      if (dir_ec) break;
      const auto name = ReadSmallFile(it->path() / "name");
      if (!name || *name != "nvme") continue;
      Device dev;
      auto hwmon = it->path();
      if (target) {
        // Pin the physical path: a new drive may reuse a class/hwmon index after hotplug.
        std::error_code ec;
        hwmon = fs::canonical(hwmon, ec);
        if (ec) continue;
        dev.hwmon = hwmon;
        dev.controller = spill_storage::ControllerAt(hwmon / "device");
        if (!target->contains(dev.controller)) continue;
        found.insert(dev.controller);
      }
      layout.found_nvme = true;
      for (int idx = 1; idx <= 16; ++idx) {
        const fs::path input_path = hwmon / ("temp" + std::to_string(idx) + "_input");
        const fs::path label = hwmon / ("temp" + std::to_string(idx) + "_label");
        const bool is_sensor2 = IsSensor2(label);
        if (is_sensor2) dev.has_sensor2_label = true;
        std::error_code file_ec;
        const bool exists = fs::exists(input_path, file_ec);
        if (file_ec || !exists) {
          if (is_sensor2) dev.sensor2_input_missing = true;
          continue;
        }
        dev.sensors.push_back(Sensor{input_path, is_sensor2, label});
      }
      layout.devices.push_back(std::move(dev));
    }
    if (dir_ec || (target && found != *target)) layout.failed = true;
    return layout;
  }

  // A driver rebind can change the controller or channel behind a cached path.
  static double ReadLayout(const Layout& layout) {
    constexpr double kFailClosed = std::numeric_limits<double>::infinity();
    ++ThreadProbes();
    if (layout.failed) return kFailClosed;
    if (!layout.found_nvme) return 40.0;
    double host_max = -std::numeric_limits<double>::infinity();
    for (const Device& dev : layout.devices) {
      if (dev.sensor2_input_missing) return kFailClosed;
      if (!dev.controller.empty() && spill_storage::ControllerAt(dev.hwmon / "device") != dev.controller)
        return kFailClosed;
      bool read_any = false;
      bool sensor2_ok = false;
      double sensor2_max = -std::numeric_limits<double>::infinity();
      double fallback_max = -std::numeric_limits<double>::infinity();
      for (const Sensor& s : dev.sensors) {
        if (dev.has_sensor2_label && !s.sensor2) continue;
        if (!dev.controller.empty() && s.sensor2 && !IsSensor2(s.label)) return kFailClosed;
        const auto temp_c = ReadMilliCelsius(s.input);
        if (!temp_c) {
          if (s.sensor2) return kFailClosed;
          continue;
        }
        read_any = true;
        fallback_max = std::max(fallback_max, *temp_c);
        if (s.sensor2) {
          sensor2_ok = true;
          sensor2_max = std::max(sensor2_max, *temp_c);
        }
      }
      if (dev.has_sensor2_label) {
        if (!sensor2_ok) return kFailClosed;
        host_max = std::max(host_max, sensor2_max);
      } else if (read_any) {
        host_max = std::max(host_max, fallback_max);
      } else {
        return kFailClosed;
      }
    }
    return host_max;
  }

  static bool IsSensor2(const std::filesystem::path& path) {
    const auto label = ReadSmallFile(path);
    return label && (*label == "Sensor 2" || *label == "sensor 2");
  }

  static std::optional<double> ReadMilliCelsius(const std::filesystem::path& p) {
    const auto raw = ReadSmallFile(p);
    if (!raw || raw->empty()) return std::nullopt;
    try {
      size_t parsed = 0;
      const double temp_c = std::stod(*raw, &parsed) / 1000.0;
      if (parsed != raw->size() || !std::isfinite(temp_c)) return std::nullopt;
      return temp_c;
    } catch (...) {
      return std::nullopt;
    }
  }

  double RefreshLocked() {
    if (!GateApplicable()) return 40.0;
    // A failed read can mean the device set changed (hotplug, driver rebind), so resolve again.
    // Without an NVMe device every sample retries discovery, so a drive that appears or comes
    // back is read on the next sample. The periodic re-resolve catches other layout changes.
    const auto now = std::chrono::steady_clock::now();
    if (!layout_.has_value() || !layout_->found_nvme || !std::isfinite(published_c_.load(std::memory_order_relaxed)) ||
        now - resolved_at_ >= std::chrono::seconds(60)) {
      layout_ = ResolveLayout(hwmon_root_, target_);
      resolved_at_ = now;
    }
    double temp_c = ReadLayout(*layout_);
    // Latch controllers that exposed Sensor 2 so a vanished/mutated label never fails open to Composite.
    for (const Device& dev : layout_->devices) {
      if (dev.controller.empty()) continue;
      if (dev.has_sensor2_label) sensor2_controllers_seen_.insert(dev.controller);
      else if (sensor2_controllers_seen_.contains(dev.controller)) temp_c = std::numeric_limits<double>::infinity();
    }
    // A device that was seen and is now gone must not read as the nominal 40 C of a host without
    // NVMe: keep the gate closed until discovery finds as many devices again.
    max_devices_seen_ = std::max(max_devices_seen_, layout_->devices.size());
    if (layout_->devices.size() < max_devices_seen_) temp_c = std::numeric_limits<double>::infinity();
    published_c_.store(temp_c, std::memory_order_relaxed);
    published_at_ns_.store(SteadyNs(), std::memory_order_release);
    return temp_c;
  }

  static int64_t SteadyNs() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  void SamplerLoop() {
    std::unique_lock<std::mutex> lock(stop_mu_);
    while (!stop_) {
      // Tests can set a 0 ms period; keep a floor so the thread does not spin.
      const auto period = std::max(period_, std::chrono::milliseconds(1));
      if (stop_cv_.wait_for(lock, period, [this] { return stop_; })) break;
      lock.unlock();
      RefreshNow();
      lock.lock();
    }
  }

  static std::string Trim(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    return s.substr(i);
  }

  static std::optional<std::string> ReadSmallFile(const std::filesystem::path& p) {
    const auto raw = ReadBoundedPseudoFile(p, 4096);
    if (!raw) return std::nullopt;
    const size_t nl = raw->find('\n');
    return Trim(nl == std::string::npos ? *raw : raw->substr(0, nl));
  }

  std::mutex probe_mu_;  // guards target_, hwmon_root_, layout_, resolved_at_
  spill_storage::BackingTarget target_;
  std::filesystem::path hwmon_root_ = "/sys/class/hwmon";
  std::optional<Layout> layout_;
  std::chrono::steady_clock::time_point resolved_at_{};
  size_t max_devices_seen_ = 0;
  spill_storage::Controllers sensor2_controllers_seen_;
  // 40.0 C until the first reading, as before the sampler existed; only spill-enabled backends
  // consult the value, and they call StartSampler(), which publishes a reading first.
  std::atomic<double> published_c_{40.0};
  std::atomic<int64_t> published_at_ns_{0};  // 0: nothing published yet
  // 10 sampler periods: a reading the sampler has not refreshed in that time is not trusted.
  std::atomic<int64_t> max_age_ns_{int64_t(5'000'000'000)};
  std::atomic<bool> has_override_{false};
  std::atomic<double> override_c_{0.0};

  std::mutex stop_mu_;  // guards stop_ and period_
  std::condition_variable stop_cv_;
  bool stop_ = false;
  std::chrono::milliseconds period_{500};
  bool sampler_requested_ = false;
  std::thread sampler_;
};

}  // namespace crucible::nemochonk
