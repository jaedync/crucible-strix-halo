#pragma once

#include <string>
#include <string_view>

namespace crucible {
// Linux names a path nvme<subsystem>c<controller>n<namespace>. Without a c field,
// prefer the device link over the name because a multipath head can span controllers.
inline std::string NvmeControllerName(std::string_view dev) {
  if (!dev.starts_with("nvme")) return {};
  dev.remove_prefix(4);
  auto take_number = [&] {
    const auto number = dev.substr(0, dev.find_first_not_of("0123456789"));
    dev.remove_prefix(number.size());
    return number;
  };
  auto controller = take_number();
  if (controller.empty()) return {};
  if (!dev.empty()) {
    if (dev.starts_with('c')) {
      dev.remove_prefix(1);
      controller = take_number();
    }
    if (controller.empty() || !dev.starts_with('n')) return {};
    dev.remove_prefix(1);
    if (take_number().empty()) return {};
    if (dev.starts_with('p')) {
      dev.remove_prefix(1);
      if (take_number().empty()) return {};
    }
    if (!dev.empty()) return {};
  }
  return "nvme" + std::string(controller);
}

}  // namespace crucible
