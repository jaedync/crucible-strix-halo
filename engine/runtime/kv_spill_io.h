// Bounded async SSD spill store and NVMe Sensor 2 thermal monitor for unified paged KV eviction.
// All directory and file I/O uses O_NOFOLLOW | O_CLOEXEC, atomic temp-file renames, owner checks,
// runtime-identity scoping, and SHA-256 verification.
#pragma once

#include "../switches.h"
#include "batch_admission.h"
#include "kv_page_pool.h"
#include "kv_read_ahead.h"
#include "kv_reload_buffer.h"
#include "kv_spill_storage.h"
#include "kv_write_ledger.h"
#include "sha256.h"
#include "state_private_dir.h"
#include "state_siblings.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace crucible::nemochonk {

// amdgpu memory counters (/sys/class/drm/card*/device/mem_info_*), plus the KV pool's own
// allocation when they were read, so a later decision can add what the pool allocated since.
struct GpuMemCounters {
  uint64_t gtt_used = 0;
  uint64_t gtt_total = 0;
  uint64_t vram_used = 0;
  uint64_t vram_total = 0;
  uint64_t pool_bytes_at_sample = 0;
  std::chrono::steady_clock::time_point sampled_at{};
};

struct HostPressureSample {
  uint64_t host_available_bytes = 0;
  std::optional<double> psi_some_avg10;
  bool valid = false;
  // Inside an LXC container MemAvailable reports the host total (about 127 GB on a 128 GB Strix
  // Halo) and misses GPU allocations, so expansion and PSI contraction also check the GPU counters.
  std::optional<GpuMemCounters> gpu;
  bool gpu_stale = false;
  std::optional<double> psi_full_avg10;
};

inline constexpr double kTightPsi = 10.0;
// Matches /proc/pressure/memory avg10's 10-second EWMA window so one PSI spike cannot drain the pool.
inline constexpr double kPsiShrinkCooldownSeconds = 10.0;
inline constexpr uint64_t kPsiHeadroomSegments = 4;

inline bool HostBelowReserve(const HostPressureSample& ps, uint64_t reserve_bytes) noexcept {
  return ps.valid && ps.host_available_bytes < reserve_bytes;
}

// True when PSI justifies rate-limited contraction above reserve_bytes: host-wide full stalls reached
// kTightPsi, or some stalls reached kTightPsi while headroom is unknown or within kPsiHeadroomSegments
// of reserve_bytes (ignoring unrelated memory-capped sibling cgroups when host RAM and GPU memory are plentiful).
inline bool PsiContractionEligible(const HostPressureSample& ps, uint64_t reserve_bytes,
                                   uint64_t segment_bytes) noexcept {
  if (ps.psi_full_avg10.has_value() && std::isfinite(*ps.psi_full_avg10) && *ps.psi_full_avg10 >= kTightPsi) {
    return true;
  }
  if (!ps.psi_some_avg10.has_value() || !std::isfinite(*ps.psi_some_avg10) || *ps.psi_some_avg10 < kTightPsi) {
    return false;
  }
  if (!ps.valid || ps.gpu_stale) return true;
  uint64_t effective_available = ps.host_available_bytes;
  if (ps.gpu.has_value()) {
    const GpuMemCounters& g = *ps.gpu;
    const uint64_t capacity = KvSaturatingAdd(g.gtt_total, g.vram_total);
    const uint64_t used = KvSaturatingAdd(g.gtt_used, g.vram_used);
    const uint64_t gpu_free = capacity > used ? capacity - used : 0;
    effective_available = std::min(effective_available, gpu_free);
  }
  const uint64_t headroom = segment_bytes > std::numeric_limits<uint64_t>::max() / kPsiHeadroomSegments
                                ? std::numeric_limits<uint64_t>::max()
                                : segment_bytes * kPsiHeadroomSegments;
  return effective_available < KvSaturatingAdd(reserve_bytes, headroom);
}

// True when one more KV segment of seg_bytes fits in GPU memory above reserve_bytes. GPU use is
// the last counter reading plus what the pool allocated since (the counters are read only on the
// maintenance path, never in decode). Without counters (no amdgpu, unreadable) there is no limit
// here; the host-RAM check and the allocation failure path still apply.
inline bool GpuMemHasRoomForSegment(const HostPressureSample& ps, uint64_t pool_bytes_now, uint64_t seg_bytes,
                                    uint64_t reserve_bytes) noexcept {
  // Counters that were readable and are now missing or expired: other processes may have taken
  // the room, so do not grow.
  if (ps.gpu_stale) return false;
  if (!ps.gpu.has_value()) return true;
  const GpuMemCounters& g = *ps.gpu;
  const uint64_t capacity = KvSaturatingAdd(g.gtt_total, g.vram_total);
  uint64_t used = KvSaturatingAdd(g.gtt_used, g.vram_used);
  // Growth since the reading counts; a shrink earns no credit until the next reading shows it.
  if (pool_bytes_now > g.pool_bytes_at_sample) {
    used = KvSaturatingAdd(used, pool_bytes_now - g.pool_bytes_at_sample);
  }
  return used < capacity && capacity - used >= reserve_bytes && capacity - used - reserve_bytes >= seg_bytes;
}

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

// Reads live host available memory (MemAvailable - CmaFree from /proc/meminfo) and optional
// Linux PSI (/proc/pressure/memory some avg10) with a 0.5 s cache TTL and test override hook.
class HostPressureReader {
 public:
  HostPressureSample Read() {
    std::lock_guard<std::mutex> lock(mu_);
    if (override_.has_value()) return *override_;
    const auto now = std::chrono::steady_clock::now();
    if (has_sample_ && std::chrono::duration<double>(now - last_sample_).count() < 0.5) {
      return WithGpu(last_);
    }
    last_sample_ = now;
    has_sample_ = true;
    last_ = probe_hook_ ? probe_hook_() : ProbeHost();
    return WithGpu(last_);
  }

  HostPressureReader() = default;
  HostPressureReader(const HostPressureReader&) = delete;
  HostPressureReader& operator=(const HostPressureReader&) = delete;
  ~HostPressureReader() { StopGpuSampler(); }

  // Reads the amdgpu counters on the calling thread. Never call it in decode.
  void RefreshGpuMem(uint64_t pool_bytes) {
    NotePoolBytes(pool_bytes);
    SampleGpu();
  }

  // The pool's own allocation. The sampler records it with each reading, so a later decision can
  // add only what the pool allocated after the reading. No I/O.
  void NotePoolBytes(uint64_t bytes) noexcept { pool_bytes_.store(bytes, std::memory_order_relaxed); }

  // Reads the counters once, then on a background thread. Other processes can allocate GPU memory
  // during a long decode, so a reading from the last open or tick is not enough.
  void StartGpuSampler(std::chrono::milliseconds period = std::chrono::milliseconds(500)) {
    if (gpu_sampler_.joinable()) return;
    SampleGpu();
    {
      std::lock_guard<std::mutex> lock(gpu_stop_mu_);
      gpu_stop_ = false;
      gpu_period_ = std::max(period, std::chrono::milliseconds(1));
    }
    gpu_sampler_ = std::thread([this] {
      std::unique_lock<std::mutex> lock(gpu_stop_mu_);
      while (!gpu_stop_) {
        if (gpu_stop_cv_.wait_for(lock, gpu_period_, [this] { return gpu_stop_; })) break;
        lock.unlock();
        SampleGpu();
        lock.lock();
      }
    });
  }

  void StopGpuSampler() {
    {
      std::lock_guard<std::mutex> lock(gpu_stop_mu_);
      gpu_stop_ = true;
    }
    gpu_stop_cv_.notify_all();
    if (gpu_sampler_.joinable()) gpu_sampler_.join();
  }

  void SetGpuMaxAgeForTest(std::chrono::milliseconds age) {
    std::lock_guard<std::mutex> lock(mu_);
    gpu_max_age_ = age;
  }

  // DRM probes run on the calling thread. Tests use it to prove the decode thread does none.
  static uint64_t DrmProbesOnThisThread() noexcept { return DrmProbes(); }

  void SetDrmRootForTest(std::filesystem::path root) {
    std::lock_guard<std::mutex> lock(mu_);
    drm_root_ = std::move(root);
  }

  // The amdgpu card with the largest GTT (the APU); nullopt if no card exposes the counters.
  static std::optional<GpuMemCounters> ProbeDrm(const std::filesystem::path& root = "/sys/class/drm") {
    namespace fs = std::filesystem;
    ++DrmProbes();
    std::error_code ec;
    fs::directory_iterator it(root, ec);
    if (ec) return std::nullopt;
    std::optional<GpuMemCounters> best;
    for (const fs::directory_iterator end; it != end; it.increment(ec)) {
      if (ec) break;
      const std::string name = it->path().filename().string();
      // card0 is a device; card0-DP-1 is a connector.
      if (!name.starts_with("card") || name.find('-') != std::string::npos) continue;
      const fs::path dev = it->path() / "device";
      const auto gtt_total = ReadCounter(dev / "mem_info_gtt_total");
      if (!gtt_total || *gtt_total == 0) continue;
      if (best.has_value() && best->gtt_total >= *gtt_total) continue;
      // A missing use reading must not remove a known capacity ceiling.
      const uint64_t gtt_used = ReadCounter(dev / "mem_info_gtt_used").value_or(*gtt_total);
      GpuMemCounters g;
      g.gtt_total = *gtt_total;
      g.gtt_used = gtt_used;
      // VRAM adds capacity only when its use is readable too; otherwise it would count as free.
      const auto vram_used = ReadCounter(dev / "mem_info_vram_used");
      const auto vram_total = ReadCounter(dev / "mem_info_vram_total");
      if (vram_used && vram_total) {
        g.vram_used = *vram_used;
        g.vram_total = *vram_total;
      }
      best = g;
    }
    return best;
  }

  void Invalidate() {
    std::lock_guard<std::mutex> lock(mu_);
    has_sample_ = false;
  }

  HostPressureSample ReadFresh() {
    std::lock_guard<std::mutex> lock(mu_);
    if (override_.has_value()) return *override_;
    last_sample_ = std::chrono::steady_clock::now();
    has_sample_ = true;
    last_ = probe_hook_ ? probe_hook_() : ProbeHost();
    return WithGpu(last_);
  }

  void SetOverrideForTest(std::optional<HostPressureSample> sample) {
    std::lock_guard<std::mutex> lock(mu_);
    override_ = sample;
  }

  void SetProbeHookForTest(std::function<HostPressureSample()> hook) {
    std::lock_guard<std::mutex> lock(mu_);
    probe_hook_ = std::move(hook);
    has_sample_ = false;
  }

  static HostPressureSample ProbeHost() {
    HostPressureSample s;
    if (const auto avail = crucible::AvailableHostMemory(); avail.has_value()) {
      s.host_available_bytes = *avail;
      s.valid = true;
    }
    if (const auto text = ReadBoundedPseudoFile("/proc/pressure/memory", 4096); text.has_value()) {
      s.psi_some_avg10 = crucible::ParsePsiSomeAvg10(*text);
      s.psi_full_avg10 = crucible::ParsePsiFullAvg10(*text);
    }
    return s;
  }

 private:
  static uint64_t& DrmProbes() noexcept {
    thread_local uint64_t probes = 0;
    return probes;
  }

  HostPressureSample WithGpu(HostPressureSample s) const {
    if (s.gpu.has_value()) return s;
    s.gpu = gpu_;
    if (gpu_seen_ && (!gpu_.has_value() || std::chrono::steady_clock::now() - gpu_->sampled_at > gpu_max_age_)) {
      s.gpu_stale = true;
    }
    return s;
  }

  void SampleGpu() {
    std::filesystem::path root;
    {
      std::lock_guard<std::mutex> lock(mu_);
      root = drm_root_;
    }
    auto g = ProbeDrm(root);  // outside mu_: a slow sysfs read must not block Read()
    std::lock_guard<std::mutex> lock(mu_);
    if (g.has_value()) {
      g->pool_bytes_at_sample = pool_bytes_.load(std::memory_order_relaxed);
      g->sampled_at = std::chrono::steady_clock::now();
      gpu_seen_ = true;
    }
    gpu_ = g;
  }

  static std::optional<uint64_t> ReadCounter(const std::filesystem::path& p) {
    const auto raw = ReadBoundedPseudoFile(p, 4096);
    if (!raw) return std::nullopt;
    size_t i = 0;
    while (i < raw->size() && ((*raw)[i] == ' ' || (*raw)[i] == '\t' || (*raw)[i] == '\n' || (*raw)[i] == '\r')) ++i;
    size_t j = i;
    while (j < raw->size() && (*raw)[j] >= '0' && (*raw)[j] <= '9') ++j;
    if (j == i) return std::nullopt;
    uint64_t v = 0;
    const auto [ptr, ec] = std::from_chars(raw->data() + i, raw->data() + j, v);
    if (ec != std::errc{} || ptr != raw->data() + j) return std::nullopt;
    return v;
  }

  std::mutex mu_;
  std::optional<HostPressureSample> override_;
  std::function<HostPressureSample()> probe_hook_;
  std::chrono::steady_clock::time_point last_sample_{};
  bool has_sample_ = false;
  HostPressureSample last_{};
  std::optional<GpuMemCounters> gpu_;
  bool gpu_seen_ = false;  // counters were readable once; later gaps fail closed
  // 4 sampler periods.
  std::chrono::steady_clock::duration gpu_max_age_ = std::chrono::seconds(2);
  std::filesystem::path drm_root_ = "/sys/class/drm";
  std::atomic<uint64_t> pool_bytes_{0};
  std::mutex gpu_stop_mu_;  // guards gpu_stop_ and gpu_period_
  std::condition_variable gpu_stop_cv_;
  bool gpu_stop_ = false;
  std::chrono::milliseconds gpu_period_{500};
  std::thread gpu_sampler_;
};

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

struct SpillStoreConfig {
  std::string state_dir;
  uint64_t max_disk_bytes = uint64_t(64) << 30;
  uint32_t write_delay_ms = 0;
  uint64_t page_payload_bytes = crucible::kNemoPagePayloadBytes;
  // Runtime identity digest scoping checkpoint, numerics mode (exact/packed), MTP enabled,
  // ablation mode (stock/process/request), ablation sidecar SHA-256, and KV layout version.
  BlockDigest runtime_identity{};
  // The age of the other identities' byte count while the disk cap has room (state_siblings.h).
  double sibling_scan_seconds = 60;
  // Families with a speculative (DSpark) window in the checkpoint payload: true when the payload's window is valid.
  // The store keeps the answer with the disk entry, so a plan can skip a checkpoint that cannot serve a speculative
  // request without a read. Null: no such window, and the entry is recorded as not valid.
  bool (*checkpoint_mtp_valid)(const std::vector<uint8_t>& payload) = nullptr;
  // Families with encoder-only checkpoints report decoder validity from the last four payload bytes.
  bool (*checkpoint_decoder_valid)(std::span<const uint8_t> trailer) = nullptr;
  std::function<void(const std::string&)> log;  // default stderr
  std::function<void()> after_root_check;       // tests: runs after first CheckStateRoot, before open
};

struct CompletedSpill {
  int32_t page_id = kInvalidPageId;
  bool is_gdp = false;
  SpillTicket aux_ticket{};
  bool succeeded = false;
  uint64_t bytes_written = 0;
  KvDayWrites day_writes{};  // the ledger after this write: the bytes of all engines on the state folder
};

// Asynchronous bounded SSD spill writer and verified reader for 64-token KV pages and GDP checkpoints.
// max_disk_bytes covers the whole state folder: these files plus the folders of other identities that no live engine
// holds (state_siblings.h). When another live engine holds this identity, the store is off: it reads and writes nothing.
class KvPageSpillStore {
 public:
  explicit KvPageSpillStore(SpillStoreConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.state_dir.empty()) throw std::invalid_argument("KvPageSpillStore state_dir is empty");
    if (cfg_.page_payload_bytes == 0) throw std::invalid_argument("KvPageSpillStore page_payload_bytes is zero");
    if (!cfg_.log) cfg_.log = [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); };
    const char* home = crucible::SwitchText("HOME");
    const auto verdict = CheckStateRoot(std::filesystem::path(cfg_.state_dir), home, ::geteuid(), ::getegid());
    if (!verdict.Accepted()) {
      throw std::runtime_error("KvPageSpillStore: the state directory is not accepted: " + verdict.message);
    }
    if (cfg_.after_root_check) cfg_.after_root_check();
    auto opened = OpenPrivateDirectory(verdict.path, PrivateDirRule::Process(), /*make=*/true);
    if (!opened.Ok()) throw std::runtime_error("KvPageSpillStore: " + opened.message);
    const auto again = CheckStateRoot(verdict.path, home, ::geteuid(), ::getegid());
    if (!again.Accepted() || again.path != verdict.path) {
      throw std::runtime_error("KvPageSpillStore: the state directory is not accepted: " +
                               (again.Accepted() ? verdict.path.string() + " changed while opening" : again.message));
    }
    struct stat fd_st{}, path_st{};
    if (::fstat(opened.fd.Get(), &fd_st) != 0 || ::lstat(again.path.c_str(), &path_st) != 0 ||
        fd_st.st_dev != path_st.st_dev || fd_st.st_ino != path_st.st_ino) {
      throw std::runtime_error("KvPageSpillStore: the state directory changed while opening");
    }
    cfg_.state_dir = again.path.string();
    const std::string own = std::string(kKvPagesFolder) + "/" + IdentityDirName(cfg_.runtime_identity);
    siblings_.emplace(std::move(opened.fd), own, cfg_.log, cfg_.sibling_scan_seconds);
    auto hold = siblings_->Hold(cfg_.max_disk_bytes);
    if (!hold.Ok()) {
      // ENOENT: other engines removed the folder at each try. Both cases pass, so the engine runs without the tier.
      if (!hold.busy && hold.error != ENOENT)
        throw std::runtime_error("KvPageSpillStore: cannot open or lock " + own + ": " + std::strerror(hold.error));
      cfg_.log("kv-pool: spill off reason=" +
               (hold.busy ? std::string("locked") : "lock errno=" + std::to_string(hold.error)) + " dir=" + own);
      return;
    }
    kv_root_fd_ = std::move(hold.parent);
    dir_fd_ = std::move(hold.folder);
    lock_ = std::move(hold.lock);
    ledger_.emplace(kv_root_fd_.Get(), cfg_.log);

    ScanExistingFiles();
    siblings_->Trim(disk_used_bytes_, 0, cfg_.max_disk_bytes, /*force=*/true);
    DemoteProtectedToCapLocked();
    EnforceDiskCapLocked(0);
    worker_ = std::thread([this] { WorkerLoop(); });
  }

  // The store, or null when another live engine holds this identity (the pool then runs without a disk tier).
  static std::unique_ptr<KvPageSpillStore> Open(SpillStoreConfig cfg) {
    auto store = std::make_unique<KvPageSpillStore>(std::move(cfg));
    return store->Enabled() ? std::move(store) : nullptr;
  }
  bool Enabled() const noexcept { return lock_.Valid(); }

  ~KvPageSpillStore() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      paused_for_test_ = false;
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  KvPageSpillStore(const KvPageSpillStore&) = delete;
  KvPageSpillStore& operator=(const KvPageSpillStore&) = delete;

  static BlockDigest ComputeRuntimeIdentity(std::string_view key) {
    static constexpr char kTag[] = "crucible-kv-runtime-identity-v2";
    Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
    sha.Update(reinterpret_cast<const uint8_t*>(key.data()), key.size());
    return sha.Digest();
  }

  static std::string IdentityDirName(const BlockDigest& id) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(32);
    for (size_t i = 0; i < 16; ++i) {
      out.push_back(kHex[id[i] >> 4]);
      out.push_back(kHex[id[i] & 0x0f]);
    }
    return out;
  }

  // A nested bind mount can put the page files on a different device from --state-dir.
  std::filesystem::path PageDirectory() const {
    return std::filesystem::path(cfg_.state_dir) / kKvPagesFolder / IdentityDirName(cfg_.runtime_identity);
  }

  std::string PageFileStem(const PageKey& key) const {
    return PageFileStemForIdentity(cfg_.runtime_identity, key);
  }

  static std::string PageFileStemForIdentity(const BlockDigest& runtime_identity, const PageKey& key) {
    static constexpr char kTag[] = "crucible-kv-spill-file-v2";
    Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
    sha.Update(runtime_identity.data(), runtime_identity.size());
    sha.Update(key.tenant.data(), key.tenant.size());
    sha.Update(key.prefix_block_hash.data(), key.prefix_block_hash.size());
    sha.Update(key.image_digest.data(), key.image_digest.size());
    return sha.HexDigest();
  }

  // Reads the persisted daily write ledger in kv_pages_v1/write-ledger for `today_day_id`.
  uint64_t ReadDailyLedger(uint64_t today_day_id) { return ledger_ ? ledger_->Start(today_day_id) : 0; }

  // Enqueues an async write of `payload` (copied on host) for `page_id` and `key`.
  void EnqueueSpill(int32_t page_id, const PageKey& key, std::vector<uint8_t> payload, uint64_t day_id = 0,
                    bool is_protected = false) {
    Enqueue(SpillJob{page_id, /*is_gdp=*/false, is_protected, SpillTicket{}, day_id, key, std::move(payload)});
  }

  // Enqueues an async write-through of a RAM-resident KV page charged through SpillBudget's auxiliary write path.
  void EnqueueWriteThrough(const PageKey& key, std::vector<uint8_t> payload, SpillTicket aux_ticket,
                           uint64_t day_id = 0, bool is_protected = true) {
    Enqueue(SpillJob{kInvalidPageId, /*is_gdp=*/false, is_protected, aux_ticket, day_id, key, std::move(payload)});
  }

  // Enqueues an async O(1) GDP checkpoint write charged through SpillBudget's auxiliary write path.
  void EnqueueGdpSpill(const PageKey& key, std::vector<uint8_t> payload, SpillTicket aux_ticket, uint64_t day_id = 0,
                       bool is_protected = false) {
    const bool mtp_valid = cfg_.checkpoint_mtp_valid && cfg_.checkpoint_mtp_valid(payload);
    const bool decoder_valid = cfg_.checkpoint_decoder_valid && payload.size() >= kWindowTrailerBytes &&
                               cfg_.checkpoint_decoder_valid(std::span(payload).last(kWindowTrailerBytes));
    Enqueue(SpillJob{kInvalidPageId, /*is_gdp=*/true, is_protected, aux_ticket, day_id, key, std::move(payload),
                     mtp_valid, decoder_valid});
  }

  // Drains finished async spills while preserving reserved capacity so WorkerLoop never allocates on completion.
  std::vector<CompletedSpill> DrainCompleted() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<CompletedSpill> out(completed_);
    completed_.clear();
    return out;
  }

  // Admission can resume as soon as enough page writes finish, before the queue empties.
  bool WaitForCompletion(std::chrono::steady_clock::time_point deadline) {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait_until(lock, deadline, [this] { return !completed_.empty() || (queue_.empty() && !writing_); });
    return !completed_.empty();
  }

  // Deterministic test gate: holds queued writes in the worker until resumed (zero wall-clock sleeps).
  // Pausing waits for any already-started write to finish so subsequent enqueues stay pending.
  void SetWorkerPausedForTest(bool paused) {
    std::unique_lock<std::mutex> lock(mu_);
    paused_for_test_ = paused;
    if (paused) {
      done_cv_.wait(lock, [this] { return !writing_; });
    } else {
      lock.unlock();
      cv_.notify_all();
    }
  }

  // Waits until all queued async writes finish (used on clean shutdown and deterministic tests).
  void Flush() {
    std::unique_lock<std::mutex> lock(mu_);
    if (paused_for_test_) {
      paused_for_test_ = false;
      cv_.notify_all();
    }
    done_cv_.wait(lock, [this] { return queue_.empty() && !writing_; });
  }

  // True while a KV page write for key is queued or in progress. Check it before HasPage(): the
  // worker records the disk entry before it clears the in-progress mark, so the two together see
  // a page that is either on its way or on disk.
  bool HasPendingPage(const PageKey& key) { return HasPending(key, false); }
  bool HasPendingGdp(const PageKey& key, bool require_mtp = false, bool require_decoder = false) {
    return HasPending(key, true, require_mtp, require_decoder);
  }
  size_t PagePayloadBytes() const noexcept { return cfg_.page_payload_bytes; }
  uint64_t FixedReads() const noexcept { return reload_.fixed.load(std::memory_order_relaxed); }
  uint64_t BufferedReads() const noexcept { return reload_.buffered.load(std::memory_order_relaxed); }

  // require_mtp: only a checkpoint whose speculative window is valid counts (SpillStoreConfig::checkpoint_mtp_valid).
  bool HasGdpCheckpoint(const PageKey& key, bool require_mtp = false, bool require_decoder = false) {
    const std::string name = PageFileStem(key) + ".gdp";
    std::lock_guard<std::mutex> lock(disk_mu_);
    const auto it = disk_map_.find(name);
    return it != disk_map_.end() && (!require_mtp || it->second.it->mtp_valid) &&
           (!require_decoder || it->second.it->decoder_valid);
  }

  bool HasPending(const PageKey& key, bool gdp, bool require_mtp = false, bool require_decoder = false) {
    std::lock_guard<std::mutex> lock(mu_);
    if (writing_ && writing_gdp_ == gdp && writing_key_ == key && (!require_mtp || writing_mtp_valid_) &&
        (!require_decoder || writing_decoder_valid_)) return true;
    for (const SpillJob& job : queue_) {
      if (job.is_gdp == gdp && job.key == key && (!require_mtp || job.mtp_valid) &&
          (!require_decoder || job.decoder_valid)) return true;
    }
    return false;
  }

  bool HasPage(const PageKey& key) {
    const std::string name = PageFileStem(key) + ".kvp";
    std::lock_guard<std::mutex> lock(disk_mu_);
    return disk_map_.contains(name);
  }

  // Reads and verifies a spilled KV page from SSD into `dst` (size `dst_bytes`).
  // A corrupt or mismatched file leaves and is a miss. An error of the system (no free file descriptor, an I/O error) is
  // a miss too, and the file stays.
  bool TryReloadPage(const PageKey& key, uint8_t* dst, size_t dst_bytes) {
    if (!dst || dst_bytes != cfg_.page_payload_bytes) return false;
    const auto copy = [&](std::span<const uint8_t> payload) { std::memcpy(dst, payload.data(), dst_bytes); };
    if (!ReloadFile(PageFileStem(key) + ".kvp", kKvMagic, key, dst_bytes, copy)) return false;
    pages_reloaded_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  // Reloads the pages of keys in order. Threads read and verify the next pages early, but the disk index changes only when
  // the caller takes a page. The index, its LRU order and the counters are then those of one TryReloadPage per page, also
  // when the caller stops early. The caller keeps the store and the keys alive.
  class PageReload {
   public:
    PageReload(KvPageSpillStore& store, std::span<const PageKey> keys, size_t page_bytes)
        : store_(store), keys_(keys), page_bytes_(page_bytes) {
      if (page_bytes != store.cfg_.page_payload_bytes) return;
      // A direct read fills whole blocks.
      const size_t item_bytes = (kHeaderBytes + page_bytes + kDigestBytes + KvReadAhead::kAlign - 1) &
                                ~(KvReadAhead::kAlign - 1);
      const auto limits = KvReadAhead::LimitsFor(keys.size(), item_bytes);
      if (!limits.threads) return;
      ahead_.emplace(keys.size(), item_bytes, limits, [this](size_t item, std::span<uint8_t> out) {
        return store_.ReadPageAhead(keys_[item], page_bytes_, out);
      });
    }
    PageReload(const PageReload&) = delete;
    PageReload& operator=(const PageReload&) = delete;

    // The payload of the next page, valid until the next call. Null: a miss, or no page is left.
    const uint8_t* Next() {
      if (taken_ == keys_.size()) return nullptr;
      const PageKey& key = keys_[taken_++];
      const uint8_t* file = ahead_ ? ahead_->Next() : nullptr;
      // The cap can evict a page after a thread read it. Such a page is a miss, as it is for TryReloadPage.
      if (file && store_.TouchDiskEntry(store_.PageFileStem(key) + ".kvp")) {
        store_.pages_reloaded_.fetch_add(1, std::memory_order_relaxed);
        return file + kHeaderBytes;
      }
      own_.resize(page_bytes_);
      return store_.TryReloadPage(key, own_.data(), own_.size()) ? own_.data() : nullptr;
    }

   private:
    KvPageSpillStore& store_;
    const std::span<const PageKey> keys_;
    const size_t page_bytes_;
    size_t taken_ = 0;
    std::vector<uint8_t> own_;
    std::optional<KvReadAhead> ahead_;  // last: its threads end before the other members
  };

  bool TryReloadGdpCheckpoint(const PageKey& key, std::vector<uint8_t>& out, size_t expected_bytes) {
    const auto copy = [&](std::span<const uint8_t> payload) { out.assign(payload.begin(), payload.end()); };
    return ReloadFile(PageFileStem(key) + ".gdp", kGdpMagic, key, expected_bytes, copy);
  }

  uint64_t DiskUsedBytes() {
    std::lock_guard<std::mutex> lock(disk_mu_);
    return disk_used_bytes_;
  }

  size_t DiskFileCount() {
    std::lock_guard<std::mutex> lock(disk_mu_);
    return disk_map_.size();
  }

  uint64_t SpilledPagesOnDisk() {
    std::lock_guard<std::mutex> lock(disk_mu_);
    return spilled_kv_pages_;
  }

  uint64_t SpilledBytesOnDisk() {
    std::lock_guard<std::mutex> lock(disk_mu_);
    return spilled_kv_bytes_;
  }

  uint64_t ProtectedBytesOnDisk() {
    std::lock_guard<std::mutex> lock(disk_mu_);
    return protected_used_bytes_;
  }

  uint64_t PagesReloadedTotal() const noexcept {
    return pages_reloaded_.load(std::memory_order_relaxed);
  }

  double WriteRateMbPerSec() {
    std::lock_guard<std::mutex> lock(rate_mu_);
    const auto now = std::chrono::steady_clock::now();
    PruneWriteSamplesLocked(now);
    if (recent_writes_.empty()) return 0.0;
    uint64_t bytes = 0;
    for (const auto& s : recent_writes_) bytes += s.bytes;
    return double(bytes) / (10.0 * 1024.0 * 1024.0);
  }

 private:
  static constexpr char kKvMagic[8] = {'C', 'R', 'K', 'V', 'P', '0', '0', '2'};
  static constexpr char kGdpMagic[8] = {'C', 'R', 'G', 'D', 'P', '0', '0', '2'};
  static constexpr size_t kHeaderBytes = 8 + 4 + 4 + 32 + 32 + 32 + 32;  // 144 bytes (includes runtime_identity)
  static constexpr size_t kDigestBytes = 32;
  static constexpr uint32_t kFlagProtected = 1u;
  static constexpr uint32_t kFlagMtpValid = 2u;
  static constexpr uint32_t kFlagDecoderValid = 4u;
  static constexpr uint32_t kFlagEncoderOnly = 8u;
  static constexpr size_t kWindowTrailerBytes = 4;

  struct SpillJob {
    int32_t page_id = kInvalidPageId;
    bool is_gdp = false;
    bool is_protected = false;
    SpillTicket aux_ticket{};
    uint64_t day_id = 0;
    PageKey key{};
    std::vector<uint8_t> payload;
    bool mtp_valid = false;
    bool decoder_valid = false;
  };

  // Window flags describe the file, not its LRU place, so they live in the list node: a promotion or a demotion moves
  // the whole node. Only a new write or the startup scan sets the flags. The generation identifies one file: a
  // later write of the same page gets a new number, so a reload that failed on the old file does not remove the new one.
  struct DiskEntry {
    std::string name;
    uint64_t bytes = 0;
    bool mtp_valid = false;
    bool decoder_valid = false;
    uint64_t generation = 0;
  };

  struct DiskMapEntry {
    std::list<DiskEntry>::iterator it;
    bool is_protected = false;
  };

  // A store that is off fails each write at once, so the pool frees the page and returns the budget ticket.
  void Enqueue(SpillJob job) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (Enabled()) {
        completed_.reserve(completed_.size() + queue_.size() + (writing_ ? 1 : 0) + 1);
        queue_.push_back(std::move(job));
      } else {
        completed_.push_back(CompletedSpill{job.page_id, job.is_gdp, job.aux_ticket, false, 0});
      }
    }
    (Enabled() ? cv_ : done_cv_).notify_one();
  }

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

  // false with errno, or with errno 0 when the file ends early.
  static bool ReadAll(int fd, uint8_t* data, size_t bytes) {
    size_t off = 0;
    while (off < bytes) {
      const ssize_t n = ::read(fd, data + off, bytes - off);
      if (n < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (n == 0) {
        errno = 0;
        return false;
      }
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

  // Older files have neither window flag. Read just the trailer for the index. Reload still verifies the full file.
  bool DecoderValidOnDisk(int fd, uint64_t bytes, uint32_t flags) const {
    if (flags & (kFlagDecoderValid | kFlagEncoderOnly)) return (flags & kFlagDecoderValid) != 0;
    if (!cfg_.checkpoint_decoder_valid || bytes < kHeaderBytes + kWindowTrailerBytes + kDigestBytes) return false;
    std::array<uint8_t, kWindowTrailerBytes> trailer{};
    const off_t offset = static_cast<off_t>(bytes - kDigestBytes - trailer.size());
    return ::lseek(fd, offset, SEEK_SET) == offset && ReadAll(fd, trailer.data(), trailer.size()) &&
           cfg_.checkpoint_decoder_valid(trailer);
  }

  void ScanExistingFiles() {
    std::vector<std::string> names;
    if (const int error = StateFolderNames(dir_fd_.Get(), names)) {
      cfg_.log("state_disk walk_error dir=" + std::string(kKvPagesFolder) + "/" +
               IdentityDirName(cfg_.runtime_identity) + " errno=" + std::to_string(error));
    }
    const uid_t my_uid = ::geteuid();
    for (const std::string& name : names) {
      if (name.find(".tmp.") != std::string::npos) {
        ::unlinkat(dir_fd_.Get(), name.c_str(), 0);
        continue;
      }
      if (!name.ends_with(".kvp") && !name.ends_with(".gdp")) continue;
      const StateFd fd(::openat(dir_fd_.Get(), name.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
      if (!fd.Valid()) continue;
      struct stat st{};
      if (::fstat(fd.Get(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != my_uid) {
        continue;
      }
      const uint64_t bytes = static_cast<uint64_t>(std::max<off_t>(0, st.st_size));
      bool is_protected = false, mtp_valid = false, decoder_valid = false;
      std::array<uint8_t, 16> prefix{};
      if (ReadAll(fd.Get(), prefix.data(), prefix.size())) {
        const uint32_t flags = GetU32(prefix.data() + 12);
        is_protected = (flags & kFlagProtected) != 0;
        mtp_valid = (flags & kFlagMtpValid) != 0;
        decoder_valid = name.ends_with(".gdp") && DecoderValidOnDisk(fd.Get(), bytes, flags);
      }
      if (is_protected) {
        protected_lru_.push_back(DiskEntry{name, bytes, mtp_valid, decoder_valid, ++generations_});
        disk_map_[name] = DiskMapEntry{std::prev(protected_lru_.end()), true};
        protected_used_bytes_ += bytes;
      } else {
        probation_lru_.push_back(DiskEntry{name, bytes, mtp_valid, decoder_valid, ++generations_});
        disk_map_[name] = DiskMapEntry{std::prev(probation_lru_.end()), false};
      }
      disk_used_bytes_ += bytes;
      if (name.ends_with(".kvp")) {
        ++spilled_kv_pages_;
        spilled_kv_bytes_ += bytes;
      }
    }
  }

  uint64_t ProtectedCapBytes() const noexcept { return cfg_.max_disk_bytes / 2; }

  void DemoteProtectedToCapLocked() noexcept {
    const uint64_t cap = ProtectedCapBytes();
    while (protected_used_bytes_ > cap && !protected_lru_.empty()) {
      const auto node = protected_lru_.begin();
      const uint64_t bytes = node->bytes;
      const auto map_it = disk_map_.find(node->name);
      probation_lru_.splice(probation_lru_.end(), protected_lru_, node);
      protected_used_bytes_ = protected_used_bytes_ >= bytes ? protected_used_bytes_ - bytes : 0;
      if (map_it != disk_map_.end()) {
        map_it->second.it = node;
        map_it->second.is_protected = false;
      }
    }
  }

  void EnforceDiskCapLocked(uint64_t incoming) noexcept {
    while ((!probation_lru_.empty() || !protected_lru_.empty()) &&
           StateBytesOver(cfg_.max_disk_bytes, disk_used_bytes_, siblings_->Bytes(), incoming)) {
      auto& lru = !probation_lru_.empty() ? probation_lru_ : protected_lru_;
      const bool from_protected = probation_lru_.empty();
      DiskEntry victim = std::move(lru.front());
      lru.pop_front();
      if (from_protected) {
        protected_used_bytes_ = protected_used_bytes_ >= victim.bytes ? protected_used_bytes_ - victim.bytes : 0;
      }
      disk_map_.erase(victim.name);
      disk_used_bytes_ = disk_used_bytes_ >= victim.bytes ? disk_used_bytes_ - victim.bytes : 0;
      if (victim.name.ends_with(".kvp")) {
        if (spilled_kv_pages_ > 0) --spilled_kv_pages_;
        spilled_kv_bytes_ = spilled_kv_bytes_ >= victim.bytes ? spilled_kv_bytes_ - victim.bytes : 0;
      }
      ::unlinkat(dir_fd_.Get(), victim.name.c_str(), 0);
    }
  }

  void ForgetDiskEntryLocked(const std::string& name) noexcept {
    const auto it = disk_map_.find(name);
    if (it == disk_map_.end()) return;
    const uint64_t old_bytes = it->second.it->bytes;
    disk_used_bytes_ = disk_used_bytes_ >= old_bytes ? disk_used_bytes_ - old_bytes : 0;
    if (name.ends_with(".kvp")) {
      if (spilled_kv_pages_ > 0) --spilled_kv_pages_;
      spilled_kv_bytes_ = spilled_kv_bytes_ >= old_bytes ? spilled_kv_bytes_ - old_bytes : 0;
    }
    if (it->second.is_protected) {
      protected_used_bytes_ = protected_used_bytes_ >= old_bytes ? protected_used_bytes_ - old_bytes : 0;
      protected_lru_.erase(it->second.it);
    } else {
      probation_lru_.erase(it->second.it);
    }
    disk_map_.erase(it);
  }

  // Under the same hold of disk_mu_ as the rename of the file: no other thread sees one without the other.
  void RecordDiskEntryLocked(const std::string& name, uint64_t bytes, bool is_protected,
                             std::list<DiskEntry>& staged_node,
                             std::unordered_map<std::string, DiskMapEntry>::node_type map_node) noexcept {
    ForgetDiskEntryLocked(name);
    EnforceDiskCapLocked(bytes);
    staged_node.front().generation = ++generations_;
    if (is_protected) {
      protected_lru_.splice(protected_lru_.end(), staged_node, staged_node.begin());
      protected_used_bytes_ += bytes;
    } else {
      probation_lru_.splice(probation_lru_.end(), staged_node, staged_node.begin());
    }
    disk_map_.insert(std::move(map_node));
    if (is_protected) DemoteProtectedToCapLocked();
    disk_used_bytes_ += bytes;
    if (name.ends_with(".kvp")) {
      ++spilled_kv_pages_;
      spilled_kv_bytes_ += bytes;
    }
  }

  // false: the page is not on disk.
  bool TouchDiskEntry(const std::string& name) {
    std::lock_guard<std::mutex> lock(disk_mu_);
    const auto it = disk_map_.find(name);
    if (it == disk_map_.end()) return false;
    if (it->second.is_protected) {
      protected_lru_.splice(protected_lru_.end(), protected_lru_, it->second.it);
    } else {
      const auto node = it->second.it;
      protected_lru_.splice(protected_lru_.end(), probation_lru_, node);
      it->second.is_protected = true;
      protected_used_bytes_ += node->bytes;
      DemoteProtectedToCapLocked();
    }
    return true;
  }

  // Removes the file that a reload found gone or wrong. Not when the worker wrote the page again since the reload began
  // (another generation), and not when the cap evicted it (no entry: its file left with it).
  void RemoveDiskEntry(const std::string& name, uint64_t generation) {
    std::lock_guard<std::mutex> lock(disk_mu_);
    const auto it = disk_map_.find(name);
    if (it == disk_map_.end() || it->second.it->generation != generation) return;
    ForgetDiskEntryLocked(name);
    ::unlinkat(dir_fd_.Get(), name.c_str(), 0);
  }

  std::optional<uint64_t> DiskGeneration(const std::string& name) {
    std::lock_guard<std::mutex> lock(disk_mu_);
    const auto it = disk_map_.find(name);
    return it == disk_map_.end() ? std::nullopt : std::optional(it->second.it->generation);
  }

  // Reads the file of one page into whole blocks on a thread of PageReload. It pins no memory, because the threads share
  // the lock budget of the process with reload_. A bad file stays: the caller reads it again and decides.
  bool ReadPageAhead(const PageKey& key, size_t payload_bytes, std::span<uint8_t> blocks) {
    if (payload_bytes > std::numeric_limits<uint32_t>::max()) return false;
    const std::string name = PageFileStem(key) + ".kvp";
    if (!DiskGeneration(name)) return false;
    const auto file = blocks.first(kHeaderBytes + payload_bytes + kDigestBytes);
    return ReadVerifiedFile(name, kKvMagic, key, payload_bytes, file, [&](int fd) {
             return ReadDirect(fd, blocks, file.size()) || ReadAll(fd, file.data(), file.size());
           }) == FileState::Good;
  }

  // Reads the file into aligned blocks past the page cache. false: the file system or the file does not allow it, and
  // the descriptor is again at the start for a normal read.
  static bool ReadDirect(int fd, std::span<uint8_t> blocks, size_t bytes) {
    const int flags = ::fcntl(fd, F_GETFL);
    if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_DIRECT) != 0) return false;
    size_t got = 0;
    while (got < bytes && got % KvReadAhead::kAlign == 0) {
      const ssize_t n = ::pread(fd, blocks.data() + got, blocks.size() - got, static_cast<off_t>(got));
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) break;
      got += static_cast<size_t>(n);
    }
    return got == bytes || (::fcntl(fd, F_SETFL, flags), false);
  }

  template <class Publish>
  bool ReloadFile(const std::string& name, const char magic[8], const PageKey& key, size_t payload_bytes,
                  Publish publish) {
    if (payload_bytes > std::numeric_limits<uint32_t>::max()) return false;
    const auto generation = DiskGeneration(name);
    if (!generation) return false;
    KvReloadBuffer::Lease lease(reload_, kHeaderBytes + payload_bytes + kDigestBytes);
    const FileState state = ReadVerifiedFile(name, magic, key, payload_bytes, lease.Bytes(), [&](int fd) {
      if (lease.ReadFixed(fd)) return true;
      errno = EIO;  // no bytes: a lost read can still write to the lease
      return !lease.Bytes().empty() && ReadAll(fd, lease.Bytes().data(), lease.Bytes().size());
    });
    if (state == FileState::Good) {
      TouchDiskEntry(name);
      publish(lease.Bytes().subspan(kHeaderBytes, payload_bytes));
    }
    if (state == FileState::GoneOrWrong) RemoveDiskEntry(name, *generation);
    return state == FileState::Good;
  }

  bool WriteVerifiedFile(const std::string& name, const char magic[8], const PageKey& key,
                         const uint8_t* payload, size_t payload_bytes, bool is_protected, bool mtp_valid,
                         bool decoder_valid) {
    const uint64_t total_bytes = kHeaderBytes + payload_bytes + kDigestBytes;
    if (total_bytes > cfg_.max_disk_bytes || payload_bytes > std::numeric_limits<uint32_t>::max()) return false;
    // The folders of other identities leave before any own page. Not under disk_mu_: a removal can take seconds.
    siblings_->Trim(DiskUsedBytes(), total_bytes, cfg_.max_disk_bytes, /*force=*/false);
    if (StateBytesOver(cfg_.max_disk_bytes, 0, siblings_->Bytes(), total_bytes)) return false;  // they could not leave

    std::array<uint8_t, kHeaderBytes> hdr{};
    std::memcpy(hdr.data(), magic, 8);
    PutU32(hdr.data() + 8, static_cast<uint32_t>(payload_bytes));
    uint32_t flags = (is_protected ? kFlagProtected : 0u) | (mtp_valid ? kFlagMtpValid : 0u);
    if (cfg_.checkpoint_decoder_valid && name.ends_with(".gdp")) {
      flags |= decoder_valid ? kFlagDecoderValid : kFlagEncoderOnly;
    }
    PutU32(hdr.data() + 12, flags);
    std::memcpy(hdr.data() + 16, cfg_.runtime_identity.data(), 32);
    std::memcpy(hdr.data() + 48, key.tenant.data(), 32);
    std::memcpy(hdr.data() + 80, key.prefix_block_hash.data(), 32);
    std::memcpy(hdr.data() + 112, key.image_digest.data(), 32);

    Sha256 sha;
    sha.Update(hdr.data(), hdr.size());
    sha.Update(payload, payload_bytes);
    const auto digest = sha.Digest();

    // Pre-allocate list and map nodes before creating the staging file so renameat cannot outrun bookkeeping.
    std::list<DiskEntry> staged_node;
    staged_node.emplace_back(DiskEntry{name, total_bytes, mtp_valid, decoder_valid, 0});
    std::unordered_map<std::string, DiskMapEntry> staged_map;
    staged_map.emplace(name, DiskMapEntry{staged_node.begin(), is_protected});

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
    std::lock_guard<std::mutex> lock(disk_mu_);
    try {
      const size_t need = disk_map_.size() + 1;
      const size_t buckets = disk_map_.bucket_count();
      const size_t cap =
          static_cast<size_t>(static_cast<double>(buckets) * static_cast<double>(disk_map_.max_load_factor()));
      if (buckets <= 1 || need > cap) {
        const size_t target = buckets <= (std::numeric_limits<size_t>::max() / 2)
                                  ? std::max<size_t>(need, buckets * 2)
                                  : need;
        disk_map_.reserve(target);
      }
    } catch (...) {
      ::unlinkat(dir_fd_.Get(), tmp_name.c_str(), 0);
      throw;
    }
    if (::renameat(dir_fd_.Get(), tmp_name.c_str(), dir_fd_.Get(), name.c_str()) != 0) {
      ::unlinkat(dir_fd_.Get(), tmp_name.c_str(), 0);
      return false;
    }
    RecordDiskEntryLocked(name, total_bytes, is_protected, staged_node, staged_map.extract(staged_map.begin()));
    return true;
  }

  // Unread: an error of the system says nothing about the file.
  enum class FileState { Good, GoneOrWrong, Unread };

  // read_file(fd) fills buf. false with errno, or with errno 0 when the file ends early.
  template <class ReadFile>
  FileState ReadVerifiedFile(const std::string& name, const char magic[8], const PageKey& expected_key,
                             size_t expected_payload_bytes, std::span<uint8_t> buf, ReadFile read_file) {
    const int fd = ::openat(dir_fd_.Get(), name.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    // ELOOP: a link has the name.
    if (fd < 0) return errno == ENOENT || errno == ELOOP ? FileState::GoneOrWrong : FileState::Unread;
    StateFd owned(fd);
    struct stat st{};
    if (::fstat(fd, &st) != 0) return FileState::Unread;
    if (!S_ISREG(st.st_mode) || st.st_uid != ::geteuid() || static_cast<uint64_t>(st.st_size) != buf.size()) {
      return FileState::GoneOrWrong;
    }
    if (!read_file(fd)) return errno ? FileState::Unread : FileState::GoneOrWrong;
    if (std::memcmp(buf.data(), magic, 8) != 0) return FileState::GoneOrWrong;
    if (GetU32(buf.data() + 8) != expected_payload_bytes) return FileState::GoneOrWrong;
    if (std::memcmp(buf.data() + 16, cfg_.runtime_identity.data(), 32) != 0 ||
        std::memcmp(buf.data() + 48, expected_key.tenant.data(), 32) != 0 ||
        std::memcmp(buf.data() + 80, expected_key.prefix_block_hash.data(), 32) != 0 ||
        std::memcmp(buf.data() + 112, expected_key.image_digest.data(), 32) != 0) {
      return FileState::GoneOrWrong;
    }
    Sha256 sha;
    sha.Update(buf.data(), kHeaderBytes + expected_payload_bytes);
    const auto digest = sha.Digest();
    return std::memcmp(digest.data(), buf.data() + kHeaderBytes + expected_payload_bytes, kDigestBytes) == 0
               ? FileState::Good
               : FileState::GoneOrWrong;
  }

  void WorkerLoop() {
    for (;;) {
      SpillJob job;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return stop_ || (!paused_for_test_ && !queue_.empty()); });
        if (stop_ && (paused_for_test_ || queue_.empty())) return;
        job = std::move(queue_.front());
        queue_.pop_front();
        writing_ = true;
        writing_key_ = job.key;
        writing_gdp_ = job.is_gdp;
        writing_mtp_valid_ = job.mtp_valid;
        writing_decoder_valid_ = job.decoder_valid;
      }
      bool ok = false;
      KvDayWrites day_writes;
      const uint64_t payload_bytes = job.payload.size();
      try {
        if (cfg_.write_delay_ms > 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.write_delay_ms));
        }
        const std::string ext = job.is_gdp ? ".gdp" : ".kvp";
        const char* magic = job.is_gdp ? kGdpMagic : kKvMagic;
        const std::string name = PageFileStem(job.key) + ext;
        ok = WriteVerifiedFile(name, magic, job.key, job.payload.data(), job.payload.size(), job.is_protected,
                               job.mtp_valid, job.decoder_valid);
        if (ok) {
          day_writes = ledger_->Charge(job.day_id, payload_bytes);
          RecordWriteRateSample(payload_bytes);
        }
      } catch (...) {
        ok = false;
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        completed_.push_back(
            CompletedSpill{job.page_id, job.is_gdp, job.aux_ticket, ok, ok ? payload_bytes : 0, day_writes});
        writing_ = false;
        writing_key_.reset();
      }
      done_cv_.notify_all();
    }
  }

  SpillStoreConfig cfg_;
  KvReloadBuffer reload_;
  StateFd kv_root_fd_;
  StateFd dir_fd_;
  StateFd lock_;  // the hold on dir_fd_ (HoldStateIdentity); invalid: the store is off
  std::optional<StateSiblings> siblings_;  // the constructor, then the worker thread
  std::atomic<uint64_t> tmp_seq_{1};
  std::optional<KvWriteLedger> ledger_;  // in kv_root_fd_; set when the store is on

  struct WriteRateSample {
    std::chrono::steady_clock::time_point at;
    uint64_t bytes = 0;
  };
  void PruneWriteSamplesLocked(std::chrono::steady_clock::time_point now) {
    while (!recent_writes_.empty() &&
           std::chrono::duration<double>(now - recent_writes_.front().at).count() > 10.0) {
      recent_writes_.pop_front();
    }
  }
  void RecordWriteRateSample(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(rate_mu_);
    const auto now = std::chrono::steady_clock::now();
    recent_writes_.push_back(WriteRateSample{now, bytes});
    PruneWriteSamplesLocked(now);
  }

  std::mutex disk_mu_;
  std::list<DiskEntry> probation_lru_;
  std::list<DiskEntry> protected_lru_;
  std::unordered_map<std::string, DiskMapEntry> disk_map_;
  uint64_t generations_ = 0;  // DiskEntry::generation of the newest file
  uint64_t disk_used_bytes_ = 0;
  uint64_t protected_used_bytes_ = 0;
  uint64_t spilled_kv_pages_ = 0;
  uint64_t spilled_kv_bytes_ = 0;
  std::atomic<uint64_t> pages_reloaded_{0};

  std::mutex rate_mu_;
  std::deque<WriteRateSample> recent_writes_;

  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::deque<SpillJob> queue_;
  std::vector<CompletedSpill> completed_;
  bool writing_ = false;
  bool writing_gdp_ = false;
  bool writing_mtp_valid_ = false;
  bool writing_decoder_valid_ = false;
  std::optional<PageKey> writing_key_;  // Guarded by mu_.
  bool paused_for_test_ = false;        // Guarded by mu_.
  bool stop_ = false;
  std::thread worker_;
};

}  // namespace crucible::nemochonk
