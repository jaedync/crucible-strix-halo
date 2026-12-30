// Reads of /proc/meminfo that more than one layer needs, with no other dependency. The runtime and the model share them.
// CPU-visible: tests/batch_admission_test.cpp.
#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <sstream>
#include <string>

namespace crucible {
inline uint64_t SaturatedSum(uint64_t first, uint64_t second) {
  return first > UINT64_MAX - second ? UINT64_MAX : first + second;
}

// A /proc/meminfo line as key, digits, unit. Digits only (no sign, no space), a value that fits in bytes, unit kB, nothing after it.
struct MeminfoLine {
  std::string key;
  std::optional<uint64_t> bytes;  // empty: the line is malformed
};
inline MeminfoLine ParseMeminfoLine(const std::string& line) {
  std::istringstream input(line);
  std::string key, digits, unit, extra;
  input >> key >> digits >> unit;
  MeminfoLine parsed{key, std::nullopt};
  if (digits.empty() || unit != "kB" || (input >> extra)) return parsed;
  if (!std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; })) return parsed;
  uint64_t kib = 0;
  const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), kib);
  if (error != std::errc() || end != digits.data() + digits.size() || kib > UINT64_MAX / 1024) return parsed;
  parsed.bytes = kib * 1024;
  return parsed;
}

// MemAvailable less CmaFree, in bytes, from the text of /proc/meminfo: the base of every host-memory guard. The keys are
// compared exactly and the values go through ParseMeminfoLine. A missing or malformed MemAvailable line (or a malformed
// CmaFree line) gives no number; a missing CmaFree line counts as 0. The last line of a key wins.
inline std::optional<uint64_t> MemAvailableLessCmaFromMeminfo(const std::string& text) {
  std::optional<uint64_t> available;
  uint64_t cma_free = 0;
  std::istringstream file(text);
  for (std::string line; std::getline(file, line);) {
    std::istringstream first(line);
    std::string key;
    first >> key;
    if (key != "MemAvailable:" && key != "CmaFree:") continue;
    const MeminfoLine parsed = ParseMeminfoLine(line);
    if (!parsed.bytes) return std::nullopt;
    if (key == "MemAvailable:") available = *parsed.bytes;
    else cma_free = *parsed.bytes;
  }
  if (!available) return std::nullopt;
  return *available > cma_free ? *available - cma_free : 0;
}

// The credit that the amdgpu TTM page pool of freed GPU buffers (GPUReclaim, kernels 7.x) adds at a start fit. The kernel
// keeps the pool out of MemAvailable, but the next GPU allocation takes pages from it first, so a start right after
// another GPU process ended would be refused for memory that is free. The run-time guards do not use it: a host
// allocation does not reliably make the kernel shrink the pool. The counter is not always right (a host with 123 GiB
// showed 283 GiB), so the credit is the smaller of GPUReclaim and the memory that no other /proc/meminfo line accounts
// for (MemTotal less MemFree, the page cache, slab, anonymous pages, GPUActive and the other kernel lines). That rest holds
// the pool and the memory of running GPU programs. Zswap, SecPageTables, Unaccepted, Balloon and HardwareCorrupted are
// optional lines of newer kernels and VMs; they come off the rest too. 0 without a GPUReclaim line, with a pool of 0, or
// when a line that the rest needs is missing, malformed or twice in the text. A malformed or duplicate GPUReclaim line
// also gives 0: dropping an optional credit cannot over-report memory. The Rust copy is uma_fit::gpu_reclaim_credit_kb.
// The device counters cap the sum on the Rust side (cap_host) and on the C++ side (ProbeDrmRoomBytes via
// StartHostMemoryFromMeminfoCapped / AvailableHostMemoryForStart).
inline uint64_t GpuReclaimCreditFromMeminfo(const std::string& text, uint64_t* total_bytes = nullptr) {
  static constexpr const char* kRestKeys[] = {
      "MemFree:",     "Buffers:", "Cached:",     "SwapCached:", "Slab:",   "AnonPages:",    "KernelStack:",
      "PageTables:",  "Percpu:",  "VmallocUsed:", "Hugetlb:",   "GPUActive:", "Zswap:",      "SecPageTables:",
      "Unaccepted:",  "Balloon:", "HardwareCorrupted:"};
  std::set<std::string> seen;
  std::optional<uint64_t> total, gpu_reclaim;
  uint64_t accounted = 0;
  bool rest_ok = true;
  std::istringstream file(text);
  for (std::string line; std::getline(file, line);) {
    std::istringstream first(line);
    std::string key;
    first >> key;
    const bool is_reclaim = key == "GPUReclaim:", is_total = key == "MemTotal:";
    const bool is_rest = std::any_of(std::begin(kRestKeys), std::end(kRestKeys), [&](const char* rest) { return key == rest; });
    if (!is_reclaim && !is_total && !is_rest) continue;
    // A key twice leaves the parsers with two readings: no credit.
    if (!seen.insert(key).second) rest_ok = false;
    const MeminfoLine parsed = ParseMeminfoLine(line);
    if (is_reclaim) gpu_reclaim = parsed.bytes;
    else if (!parsed.bytes) rest_ok = false;
    else if (is_total) total = parsed.bytes;
    else accounted = SaturatedSum(accounted, *parsed.bytes);
  }
  if (!rest_ok || !seen.count("MemFree:") || !seen.count("Cached:") || !total || *total <= accounted) return 0;
  if (total_bytes) *total_bytes = *total;
  return std::min(gpu_reclaim.value_or(0), *total - accounted);
}

inline std::optional<uint64_t> ParseDrmCounterBytes(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file.is_open()) return std::nullopt;
  std::string token, extra;
  if (!(file >> token) || (file >> extra) || token.empty()) return std::nullopt;
  if (!std::all_of(token.begin(), token.end(), [](char c) { return c >= '0' && c <= '9'; })) return std::nullopt;
  uint64_t value = 0;
  const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
  if (error != std::errc() || end != token.data() + token.size()) return std::nullopt;
  return value;
}

// Match Rust uma_fit::gpu_room and HostPressureReader::ProbeDrm: pick the amdgpu card with the largest GTT (never
// summing cards or matching connectors). A missing gtt_used fails GTT closed to 0 free; VRAM adds capacity only when
// both vram_total and vram_used are readable. Returns nullopt when no amdgpu DRM card exposes mem_info_gtt_total > 0.
inline std::optional<uint64_t> ProbeDrmRoomBytes(const std::filesystem::path& drm_root = "/sys/class/drm") {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::directory_iterator it(drm_root, ec);
  if (ec) return std::nullopt;
  std::optional<std::pair<uint64_t, uint64_t>> best;  // (gtt_total, free_bytes)
  for (const fs::directory_iterator end; it != end; it.increment(ec)) {
    if (ec) break;
    const std::string name = it->path().filename().string();
    if (!name.starts_with("card") || name.size() == 4) continue;
    if (!std::all_of(name.begin() + 4, name.end(), [](char c) { return c >= '0' && c <= '9'; })) continue;
    const fs::path dev = it->path() / "device";
    const auto gtt_total = ParseDrmCounterBytes(dev / "mem_info_gtt_total");
    if (!gtt_total || *gtt_total == 0) continue;
    // A missing use reading must not remove a known capacity ceiling.
    const uint64_t gtt_used = ParseDrmCounterBytes(dev / "mem_info_gtt_used").value_or(*gtt_total);
    const auto vram_total = ParseDrmCounterBytes(dev / "mem_info_vram_total");
    const auto vram_used = ParseDrmCounterBytes(dev / "mem_info_vram_used");
    const uint64_t vt = (vram_total && vram_used) ? *vram_total : 0;
    const uint64_t vu = (vram_total && vram_used) ? *vram_used : 0;
    const uint64_t cap_lo = *gtt_total + vt;
    const uint64_t cap_hi = cap_lo < *gtt_total ? 1u : 0u;
    const uint64_t used_lo = gtt_used + vu;
    const uint64_t used_hi = used_lo < gtt_used ? 1u : 0u;
    uint64_t free_bytes = 0;
    if (cap_hi > used_hi || (cap_hi == used_hi && cap_lo > used_lo)) {
      const uint64_t borrow = cap_lo < used_lo ? 1u : 0u;
      const uint64_t diff_hi = cap_hi - used_hi - borrow;
      const uint64_t diff_lo = cap_lo - used_lo;
      free_bytes = diff_hi > 0 ? UINT64_MAX : diff_lo;
    }
    const std::pair<uint64_t, uint64_t> cand{*gtt_total, free_bytes};
    if (!best || cand > *best) best = cand;
  }
  return best ? std::optional<uint64_t>(best->second) : std::nullopt;
}

// Start-time host memory from /proc/meminfo (MemAvailable less CmaFree plus bounded GPUReclaim credit, capped to
// MemTotal), optionally capped by DRM GTT+VRAM headroom so drifted GPUReclaim counters cannot over-admit past free GPU
// memory when weights or another GPU process already occupy the pool.
inline std::optional<uint64_t> StartHostMemoryFromMeminfoCapped(
    const std::string& text,
    std::optional<uint64_t> drm_room = std::nullopt) {
  const auto base = MemAvailableLessCmaFromMeminfo(text);
  if (!base) return std::nullopt;
  uint64_t total = 0;
  const uint64_t credit = GpuReclaimCreditFromMeminfo(text, &total);
  const uint64_t avail = credit == 0 ? *base : std::min(SaturatedSum(*base, credit), std::max(total, *base));
  return drm_room ? std::min(avail, *drm_room) : avail;
}

// Both initial admission and optional indexes need the same UMA limit.
inline std::optional<uint64_t> AvailableHostMemoryForStart() {
  std::ifstream file("/proc/meminfo");
  std::ostringstream text;
  text << file.rdbuf();
  return StartHostMemoryFromMeminfoCapped(text.str(), ProbeDrmRoomBytes());
}

}  // namespace crucible
