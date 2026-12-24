// Optional Linux host byte streams. The operator opens the endpoints and
// owns pairing and lifetime. Do not open devices or change driver settings.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <memory>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

namespace crucible::pd::wire {
// What one side knows about its lanes while it holds them. Only Partial fences.
enum class LaneLease {
  Partial,    // bytes of this transfer can still be in a lane
  Drained,    // the lanes are empty, but the transfer has no good result yet
  Committed,  // the lanes are empty and both sides have the result
};
struct HostStreams {
  using Lanes = std::array<int, 4>;
  Lanes fd;
  std::atomic<bool> busy{false}, poisoned{false};

  explicit HostStreams(Lanes descriptors) : fd(descriptors) {}

  struct ControlLost : std::runtime_error { ControlLost() : std::runtime_error("USB4 control link lost") {} };

  struct Device {
    int flags;
    mode_t mode;
    dev_t device;
    std::string path;
  };

  template<class Inspect>
  static std::shared_ptr<HostStreams> Checked(Lanes lanes, Inspect inspect) {
    std::array<dev_t, 4> devices{};
    for (size_t i = 0; i < lanes.size(); ++i) {
      const int f = lanes[i];
      const auto info = inspect(f);
      if (f < 3 || info.flags < 0 || (info.flags & O_ACCMODE) != O_RDWR)
        throw std::invalid_argument("USB4 requires read/write descriptors");
      if (!(info.flags & O_NONBLOCK)) throw std::invalid_argument("USB4 requires nonblocking mode");
      if (!S_ISCHR(info.mode)) throw std::invalid_argument("USB4 requires a character device");
      if (major(info.device) != 10) throw std::invalid_argument("USB4 requires a misc device");
      const std::string_view name(info.path), prefix = "/dev/tbstream";
      if (!name.starts_with(prefix) || name.size() == prefix.size() ||
          name.find_first_not_of("0123456789", prefix.size()) != std::string_view::npos)
        throw std::invalid_argument("USB4 invalid device path");
      if (std::find(devices.begin(), devices.begin() + i, info.device) != devices.begin() + i)
        throw std::invalid_argument("USB4 duplicate device");
      devices[i] = info.device;
      if (fcntl(f, F_SETFD, FD_CLOEXEC) < 0)
        throw std::runtime_error("USB4 failed to protect device descriptor");
    }
    return std::make_shared<HostStreams>(lanes);
  }

  static std::shared_ptr<HostStreams> Adopt(Lanes lanes) {
    return Checked(lanes, [](int fd) {
      struct stat st{};
      if (fstat(fd, &st)) throw std::invalid_argument("USB4 invalid descriptor");
      const auto link = "/proc/self/fd/" + std::to_string(fd);
      char path[128]{};
      const auto size = readlink(link.c_str(), path, sizeof(path));
      if (size <= 0 || size_t(size) >= sizeof(path))
        throw std::invalid_argument("USB4 device path unavailable");
      return Device{fcntl(fd, F_GETFL), st.st_mode, st.st_rdev, std::string(path, size_t(size))};
    });
  }

  // The same group spans transfers. No safe way exists to resynchronize
  // partial byte streams. A lease that ends as Partial fences all lanes.
  struct Lease {
    HostStreams* group;
    LaneLease state = LaneLease::Partial;
    explicit Lease(HostStreams* streams) : group(streams) {
      if (group && group->busy.exchange(true)) throw std::runtime_error("USB4 streams busy");
    }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() {
      if (!group) return;
      if (state == LaneLease::Partial) group->poisoned = true;
      group->busy = false;
    }
  };

  // Interrupt-mode endpoints only. Retain the original monotonic deadline
  // through short reads, TX backpressure, signals and control disconnects.
  template<class Check>
  void Move(int lane, int control, char* bytes, size_t count, bool tx, Check check) const {
    const int data = fd.at(lane);
    while (count) {
      check();
      const size_t want = std::min<size_t>(count, 1 << 20);
      const ssize_t n = tx ? write(data, bytes, want) : read(data, bytes, want);
      if (n > 0) {
        // The driver is out of tree. Do not let a bad count wrap the remainder.
        if (size_t(n) > want) throw std::runtime_error("USB4 stream returned an invalid byte count");
        count -= n;
        bytes += n;
        continue;
      }
      if (n < 0 && errno == EINTR) continue;
      if (n == 0 || errno != EAGAIN) throw std::runtime_error("USB4 stream disconnected or failed");
      pollfd waits[2] = {{control, POLLRDHUP, 0}, {data, short(tx ? POLLOUT : POLLIN), 0}};
      const int rc = poll(waits, 2, 2);
      if (rc < 0 && errno == EINTR) continue;
      if (rc < 0) throw ControlLost();
      if (waits[0].revents) throw ControlLost();
      if (waits[1].revents & (POLLERR | POLLHUP | POLLNVAL))
        throw std::runtime_error("USB4 stream unavailable");
    }
  }
};
} // namespace crucible::pd::wire
