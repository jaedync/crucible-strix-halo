#pragma once

#include <linux/capability.h>
#include <sys/syscall.h>
#include <unistd.h>

constexpr bool BypassesMemlock(uid_t uid, unsigned effective) {
  return uid == 0 || (effective & (1u << CAP_IPC_LOCK));
}

inline bool CanBypassMemlock() {
  __user_cap_header_struct header{_LINUX_CAPABILITY_VERSION_3, 0};
  __user_cap_data_struct caps[_LINUX_CAPABILITY_U32S_3]{};
  // If the sandbox blocks capget, denial is not a portable assertion.
  return ::syscall(SYS_capget, &header, caps) != 0 || BypassesMemlock(::geteuid(), caps[0].effective);
}
