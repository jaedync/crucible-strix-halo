// Reads of /proc/meminfo that more than one layer needs, with no other dependency. The runtime and the model share them.
// CPU-visible: tests/batch_admission_test.cpp.
#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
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
// The device counters cap the sum on the Rust side (cap_host) and by hipMemGetInfo in the session fit.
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

}  // namespace crucible
