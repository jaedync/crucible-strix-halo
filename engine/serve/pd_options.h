// Engine-side remote prefill settings. One value per batched serve instance.
#pragma once
#include "pd_usb4.h"
#include <arpa/inet.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <optional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace crucible::pd {
struct Options {
  std::string role, identity, key_file;
  std::array<std::string, 2> bind, peer;
  int port = 0, max_rows = 23552;
  bool mtp = false, sampled = false;
  std::shared_ptr<wire::HostStreams> streams;
  std::optional<std::array<int, 4>> usb4;

  static int Number(std::string_view key, std::string_view value, int high) {
    int n = 0;
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || n <= 0 || n > high)
      throw std::invalid_argument(std::string(key) + " must be an integer in [1," + std::to_string(high) + "]");
    return n;
  }
  static std::array<std::string, 2> Addresses(std::string_view key, std::string_view value) {
    const auto comma = value.find(',');
    std::array<std::string, 2> pair{std::string(value.substr(0, comma)), std::string(value.substr(comma + 1))};
    for (const auto& ip : pair) {
      in_addr addr{};
      if (comma == value.npos || inet_pton(AF_INET, ip.c_str(), &addr) != 1 || addr.s_addr == INADDR_ANY)
        throw std::invalid_argument(std::string(key) + " needs two comma-separated IPv4 addresses");
    }
    return pair;
  }
  void Parse(std::string_view key, std::string_view value) {
    if (key == "--pd-native") role = value;
    else if (key == "--pd-bind") bind = Addresses(key, value);
    else if (key == "--pd-peer") peer = Addresses(key, value);
    else if (key == "--pd-port") port = Number(key, value, 65534);
    else if (key == "--pd-max-rows") max_rows = Number(key, value, 262144);
    else if (key == "--pd-usb4-fds") {
      std::array<int, 4> lanes{};
      for (size_t i = 0; i < lanes.size(); ++i) {
        const auto comma = value.find(',');
        if ((comma == value.npos) != (i == lanes.size() - 1))
          throw std::invalid_argument("USB4 requires exactly four stream descriptors");
        const int fd = Number(key, value.substr(0, comma), std::numeric_limits<int>::max());
        if (fd < 3 || std::find(lanes.begin(), lanes.begin() + i, fd) != lanes.begin() + i)
          throw std::invalid_argument("USB4 requires distinct non-stdio descriptors");
        lanes[i] = fd;
        if (comma != value.npos) value.remove_prefix(comma + 1);
      }
      usb4 = lanes;
    }
    else if (key == "--pd-key-file") key_file = value;
    else if (key == "--pd-identity") identity = value;
    else throw std::invalid_argument("unknown PD engine option " + std::string(key));
  }
  void Validate() {
    if (role == "send" && sampled) throw std::invalid_argument("--pd-sampled is decoder-only");
    if (role != "send" && role != "recv") throw std::invalid_argument("PD needs --pd-native send or recv");
    if (bind[0].empty() || peer[0].empty() || !port || key_file.empty())
      throw std::invalid_argument("PD needs --pd-bind, --pd-peer, --pd-port and --pd-key-file");
    if (identity.size() != 64 || identity.find_first_not_of("0123456789abcdefABCDEF") != identity.npos)
      throw std::invalid_argument("--pd-identity needs a 64-digit hexadecimal SHA-256 digest");
    // Validate the device contract once, at option parsing before model load.
    if (usb4) streams = wire::HostStreams::Adopt(*usb4);
  }
};
}  // namespace crucible::pd
