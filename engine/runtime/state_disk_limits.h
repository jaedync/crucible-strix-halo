// Shared CLI units and budget arithmetic for the snapshot and paged SSD tiers.
#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace crucible {

// Only the literal word can select unlimited writes. A numeric -1 is an input error.
inline constexpr int kUnlimitedWriteGiB = -1;
inline constexpr uint64_t kUnlimitedWriteBytes = UINT64_MAX;

inline int ParseDiskLimit(std::string_view value) {
  if (value.empty() || value.front() < '0' || value.front() > '9') return -1;
  int n = 0;
  const auto end = value.data() + value.size();
  const auto result = std::from_chars(value.data(), end, n);
  return result.ec == std::errc{} && result.ptr == end ? n : -1;
}

inline int ParseDailyWriteGiB(std::string_view value) {
  constexpr std::string_view word = "unlimited";
  if (std::equal(value.begin(), value.end(), word.begin(), word.end(), [](char c, char lower) {
        return c == lower || c == lower - ('a' - 'A');
      })) return kUnlimitedWriteGiB;
  const int n = ParseDiskLimit(value);
  if (n < 0 || n > 65536) throw std::invalid_argument("state-disk-write-gib-per-day must be in [0,65536] or unlimited");
  return n;
}

inline int ParseDiskMaxTemp(std::string_view value) {
  const int n = ParseDiskLimit(value);
  if (n < 0) throw std::invalid_argument("state-disk-max-temp-c must be a non-negative integer");
  return n;
}

inline uint64_t DailyWriteBytes(int gib) {
  return gib == kUnlimitedWriteGiB ? kUnlimitedWriteBytes : uint64_t(std::max(0, gib)) << 30;
}

inline bool ExceedsDailyLimit(uint64_t written, uint64_t reserved, uint64_t add, uint64_t cap) {
  if (cap == kUnlimitedWriteBytes) return false;
  return written > cap || reserved > cap - written || add > cap - written - reserved;
}

}  // namespace crucible
