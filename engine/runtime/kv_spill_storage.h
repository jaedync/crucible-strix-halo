// Resolve the write destination once, outside decode and the thermal sampler.
#pragma once

#include "kv_spill_zfs.h"
#include "nvme_controller.h"
#include "state_private_dir.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <linux/btrfs.h>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>

namespace crucible::spill_storage {
namespace fs = std::filesystem;
using Controllers = std::set<std::string>;
// nullopt: unknown topology (legacy host scan); empty: confirmed non-NVMe.
using BackingTarget = std::optional<Controllers>;

inline std::string Unescape(std::string_view field) {
  std::string value;
  for (size_t i = 0; i < field.size(); ++i) {
    if (field[i] == '\\' && i + 3 < field.size() && field[i + 1] >= '0' && field[i + 1] <= '3' &&
        field[i + 2] >= '0' && field[i + 2] <= '7' && field[i + 3] >= '0' && field[i + 3] <= '7') {
      value += char(64 * (field[i + 1] - '0') + 8 * (field[i + 2] - '0') + (field[i + 3] - '0'));
      i += 3;
    } else {
      value += field[i];
    }
  }
  return value;
}

struct Mount {
  std::string number, point, type, source, options;
};

inline Mount FindMount(const fs::path& file, const std::string& path, const std::string& number) {
  std::ifstream input(file);
  Mount best;
  std::string line;
  while (std::getline(input, line)) {
    std::istringstream fields(line);
    Mount m;
    std::string skip;
    if (!(fields >> skip >> skip >> m.number >> skip >> m.point >> skip)) continue;
    m.point = Unescape(m.point);
    if (m.point != "/" && path != m.point && !path.starts_with(m.point + "/")) continue;
    // An overmount can hide a longer child mount. Prefer the visible device, then the longest path.
    const bool matches = m.number == number;
    const bool best_matches = best.number == number;
    if (matches != best_matches ? best_matches : m.point.size() < best.point.size()) continue;
    while (fields >> skip && skip != "-") continue;
    if (!(fields >> m.type >> m.source >> m.options)) continue;
    m.source = Unescape(m.source);
    best = std::move(m);
  }
  return input.bad() ? Mount{} : best;
}

inline bool NonBlockFs(std::string_view type) {
  constexpr std::string_view types[] = {"nfs", "nfs4", "cifs", "smb3", "tmpfs", "ramfs", "9p", "virtiofs",
                                        "ceph", "glusterfs", "lustre", "sshfs"};
  // FUSE can also wrap a local disk (for example gocryptfs).
  if (type.starts_with("fuse.")) type.remove_prefix(5);
  return type == "rclone" || std::ranges::find(types, type) != std::end(types);
}

inline bool NonNvmeLeaf(std::string_view name) {
  constexpr std::string_view disks[] = {"sd", "vd", "xvd", "hd"};
  constexpr std::string_view numbered[] = {"nbd", "rbd", "mmcblk", "zram", "pmem"};
  constexpr auto digits = "0123456789";
  for (auto prefix : disks) {
    if (!name.starts_with(prefix)) continue;
    auto suffix = name.substr(prefix.size());
    auto part = suffix.find_first_not_of("abcdefghijklmnopqrstuvwxyz");
    return !suffix.empty() && part != 0 && (part == suffix.npos || suffix.find_first_not_of(digits, part) == suffix.npos);
  }
  for (auto prefix : numbered) {
    if (!name.starts_with(prefix)) continue;
    auto suffix = name.substr(prefix.size());
    auto part = suffix.find_first_not_of(digits);
    return !suffix.empty() && part != 0 && (part == suffix.npos || (suffix[part] == 'p' && part + 1 < suffix.size() &&
           suffix.find_first_not_of(digits, part + 1) == suffix.npos));
  }
  return false;
}

inline std::string ControllerAt(const fs::path& device) {
  std::error_code ec;
  const auto name = fs::canonical(device, ec).filename().string();
  return !ec && NvmeControllerName(name) == name ? name : std::string{};
}

// A container can expose the mount source while hiding other members in sysfs.
inline uint64_t BtrfsDeviceCount(const fs::path& dir) {
  StateFd fd(::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  btrfs_ioctl_fs_info_args info{};
  if (!fd.Valid() || ::ioctl(fd.Get(), BTRFS_IOC_FS_INFO, &info) != 0) return 0;
  return info.num_devices;
}

class Resolver {
 public:
  using DeviceCount = uint64_t (*)(const fs::path&);
  Resolver(fs::path sys, fs::path proc, ZpoolList list = ListZpool, DeviceCount count = BtrfsDeviceCount)
      : sys_(std::move(sys)), mountinfo_(std::move(proc) / "self/mountinfo"), list_(list), count_(count) {}

  BackingTarget Resolve(const fs::path& dir) {
    if (!MountAt(dir, 0)) return std::nullopt;
    return controllers_;
  }

 private:
  static constexpr unsigned kMaxDepth = 16;

  bool MountAt(fs::path dir, unsigned depth) {
    if (depth > kMaxDepth || dir.empty()) return false;
    std::error_code ec;
    dir = fs::absolute(dir, ec);
    if (ec) return false;
    fs::path path;
    while ((path = fs::canonical(dir, ec)).empty()) {
      if (ec != std::errc::no_such_file_or_directory || dir == dir.root_path()) return false;
      dir = dir.parent_path();
    }
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false;
    auto number = std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
    const auto mount = FindMount(mountinfo_, path.string(), number);
    if (NonBlockFs(mount.type)) return true;
    if (mount.type == "overlay") {
      // Only the upper layer receives writes. The host's upperdir may be invisible in a container.
      std::istringstream options(mount.options);
      std::string option;
      while (std::getline(options, option, ',')) {
        if (!option.starts_with("upperdir=/")) continue;
        const auto upper = Unescape(option.substr(9));
        return fs::is_directory(upper, ec) && MountAt(upper, depth + 1);
      }
      return false;
    }
    if (mount.type == "zfs") return Zfs(mount.source);
    const auto links = sys_ / "dev/block";
    // st_dev also works without procfs. Btrfs can use an anonymous number for each subvolume.
    auto block = fs::canonical(links / number, ec);
    if (ec && !mount.number.empty()) block = fs::canonical(links / mount.number, ec);
    if (ec) block = SourceBlock(mount.source);
    if (block.empty()) return false;
    if (mount.type == "btrfs") {
      const uint64_t expected = count_(path);
      if (expected == 1) return Walk(block, 0);
      return expected > 1 && Btrfs(block, expected);
    }
    return Walk(block, 0);
  }

  fs::path SourceBlock(const fs::path& source) const {
    if (!source.string().starts_with("/dev/")) return {};
    std::error_code ec;
    auto name = source.filename();
    if (source.parent_path() != "/dev") {
      name = fs::canonical(source, ec).filename();
      if (ec) return {};
    }
    if (name.empty() || name == "." || name == "..") return {};
    auto block = fs::canonical(sys_ / "class/block" / name, ec);
    // A bind mount can expose a kernel device name but hide the host block tree.
    if (ec) return name;
    return block;
  }

  bool Btrfs(const fs::path& block, uint64_t expected) {
    std::error_code ec;
    const fs::directory_iterator end;
    for (fs::directory_iterator it(sys_ / "fs/btrfs", ec); !ec && it != end; it.increment(ec)) {
      const auto members = it->path() / "devices";
      std::error_code probe_ec;
      if (!fs::exists(members / block.filename(), probe_ec) || probe_ec) continue;
      uint64_t count = 0;
      std::error_code member_ec;
      for (fs::directory_iterator member(members, member_ec); !member_ec && member != end;
           member.increment(member_ec)) {
        if (!Walk(member->path(), 0)) return false;
        ++count;
      }
      return !member_ec && count == expected;
    }
    return false;
  }

  bool Zfs(const std::string& source) {
    const auto members = list_(source.substr(0, source.find('/')));
    for (const auto& member : members) {
      const auto block = SourceBlock(member);
      if (block.empty() || !Walk(block, 0)) return false;
    }
    return !members.empty();
  }

  bool Multipath(const fs::path& subsystem) {
    std::error_code ec;
    bool found = false;
    const fs::directory_iterator end;
    for (fs::directory_iterator it(subsystem, ec); !ec && it != end; it.increment(ec)) {
      const auto name = it->path().filename().string();
      if (name != NvmeControllerName(name)) continue;
      if (ControllerAt(it->path()) != name) return false;
      controllers_.insert(name);
      found = true;
    }
    return !ec && found;
  }

  bool Walk(fs::path node, unsigned depth) {
    if (depth > kMaxDepth) return false;
    std::error_code ec;
    if (node.is_absolute()) {
      node = fs::canonical(node, ec);
      if (ec) return false;
      if (fs::exists(node / "partition", ec)) node = node.parent_path();
      if (ec) return false;
      if (done_.contains(node)) return true;
      if (!visiting_.insert(node).second) return false;
      const auto slaves = node / "slaves";
      if (fs::exists(slaves, ec)) {
        const fs::directory_iterator end;
        fs::directory_iterator it(slaves, ec);
        const bool stacked = it != end;
        for (; !ec && it != end; it.increment(ec)) {
          if (!Walk(it->path(), depth + 1)) return false;
        }
        if (ec) return false;
        if (stacked) return Finish(node);
      }
      if (ec) return false;
    }
    const auto name = node.filename().string();
    const auto device = node.is_absolute() ? fs::canonical(node / "device", ec) : fs::path{};
    if (device.filename().string().starts_with("nvme-subsys")) return Multipath(device) && Finish(node);
    auto ctrl = device.filename().string();
    if (ctrl != NvmeControllerName(ctrl)) ctrl.clear();
    if (ctrl.empty()) ctrl = NvmeControllerName(name);
    if (!ctrl.empty()) controllers_.insert(ctrl);
    else if (!NonNvmeLeaf(name)) return false;
    return Finish(node);
  }

  bool Finish(const fs::path& node) {
    visiting_.erase(node);
    done_.insert(node);
    return true;
  }

  fs::path sys_, mountinfo_;
  ZpoolList list_;
  DeviceCount count_;
  Controllers controllers_;
  std::set<fs::path> visiting_, done_;
};
}  // namespace crucible::spill_storage
