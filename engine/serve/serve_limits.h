// Serve startup limits and the number parser that every family's serve shares. Standard library only.
#pragma once
#include <charconv>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace crucible {
inline constexpr int kServePrefillAuto = -1, kServeMaxPrefillRows = 4096;
// The host's memory (the test host: 128 GiB), not a fit: batch startup admission checks the cache budget against free
// memory, and serial serve keeps the 8 GiB host reserve at each save.
inline constexpr int kServeMaxCacheMib = 131072;
inline constexpr int kLegacyCacheMib = 2048;
// The MemAvailable that each conversation cache save keeps free (--host-reserve-mib). The engine's own startup
// admission keeps a separate, smaller reserve.
inline constexpr int kServeHostReserveMib = 8192, kServeMinHostReserveMib = 1024;
inline void CheckHostReserve(int mib) {
  if (mib < kServeMinHostReserveMib || mib > kServeMaxCacheMib)
    throw std::runtime_error("host-reserve-mib must be an integer in [1024,131072]");
}
template <class T> inline T ServeNumber(std::string_view value) {
  T result{};
  const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
    throw std::runtime_error("serve options must contain complete numeric values");
  return result;
}
}  // namespace crucible
