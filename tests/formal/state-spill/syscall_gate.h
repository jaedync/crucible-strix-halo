// One hook before and after each system call of the stores, for the conformance replay and the live repros. The definitions
// here come before the C library's. Include this file first, and in one translation unit only.
#pragma once
#undef _FORTIFY_SOURCE  // the fortified headers define openat too
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace gate {

enum class Op { Openat, Mkdirat, Unlinkat, Renameat, Flock, Write, Close };

struct Call {
  Op op;
  int fd;            // the folder fd, or the file fd
  const char* name;  // "" for a call on a file fd
  int flags;         // open flags, unlink flags, or the flock operation
  bool after;        // false: before the call; true: after it
  long result;       // after: the result
  int fault;         // before: an errno here replaces the call
};

inline std::atomic<void (*)(Call&)> hook{nullptr};
inline std::atomic<void (*)(pthread_mutex_t*)> before_lock{nullptr};
inline std::atomic<bool (*)(const char*)> hide_name{nullptr};  // readdir leaves these names out
inline std::atomic<const int64_t*> clock{nullptr};             // the seconds of CLOCK_MONOTONIC; a sleep then returns at once

template <class Real>
long Run(Op op, int fd, const char* name, int flags, Real real) {
  const auto now = hook.load();
  if (!now) return real();
  Call call{op, fd, name, flags, false, 0, 0};
  now(call);
  if (call.fault) { errno = call.fault; return -1; }
  call.result = real();
  const int saved = errno;
  call.after = true;
  now(call);
  errno = saved;
  return call.result;
}

// The path of an open fd. A removed file has " (deleted)" at the end.
inline std::string PathOf(int fd) {
  char path[4096];
  const ssize_t n = ::readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), path, sizeof path);
  return n > 0 ? std::string(path, size_t(n)) : std::string();
}

}  // namespace gate

extern "C" int openat(int dir, const char* name, int flags, ...) {
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list list;
    va_start(list, flags);
    mode = va_arg(list, mode_t);
    va_end(list);
  }
  return int(gate::Run(gate::Op::Openat, dir, name, flags, [&] { return ::syscall(SYS_openat, dir, name, flags, mode); }));
}
extern "C" int mkdirat(int dir, const char* name, mode_t mode) noexcept {
  return int(gate::Run(gate::Op::Mkdirat, dir, name, 0, [&] { return ::syscall(SYS_mkdirat, dir, name, mode); }));
}
extern "C" int unlinkat(int dir, const char* name, int flags) noexcept {
  return int(gate::Run(gate::Op::Unlinkat, dir, name, flags, [&] { return ::syscall(SYS_unlinkat, dir, name, flags); }));
}
extern "C" int renameat(int from, const char* old_name, int to, const char* name) noexcept {
  return int(gate::Run(gate::Op::Renameat, to, name, 0, [&] { return ::syscall(SYS_renameat, from, old_name, to, name); }));
}
extern "C" int flock(int fd, int operation) noexcept {
  return int(gate::Run(gate::Op::Flock, fd, "", operation, [&] { return ::syscall(SYS_flock, fd, operation); }));
}
extern "C" ssize_t write(int fd, const void* data, size_t bytes) {
  return gate::Run(gate::Op::Write, fd, "", 0, [&] { return ::syscall(SYS_write, fd, data, bytes); });
}
extern "C" int close(int fd) {
  static const auto real = reinterpret_cast<int (*)(int)>(::dlsym(RTLD_NEXT, "close"));  // TSan must see that the number is free
  return int(gate::Run(gate::Op::Close, fd, "", 0, [&] { return long(real(fd)); }));
}
extern "C" struct dirent* readdir(DIR* dir) {
  static const auto real = reinterpret_cast<struct dirent* (*)(DIR*)>(::dlsym(RTLD_NEXT, "readdir"));
  for (;;) {
    struct dirent* entry = real(dir);
    const auto hidden = gate::hide_name.load();
    if (!entry || !hidden || !hidden(entry->d_name)) return entry;
  }
}
extern "C" int pthread_mutex_lock(pthread_mutex_t* mutex) noexcept {
  static const auto real = reinterpret_cast<int (*)(pthread_mutex_t*)>(::dlsym(RTLD_NEXT, "pthread_mutex_lock"));
  if (const auto now = gate::before_lock.load()) now(mutex);
  return real(mutex);
}
extern "C" int clock_gettime(clockid_t clock, struct timespec* time) noexcept {
  if (const int64_t* seconds = gate::clock; seconds && clock == CLOCK_MONOTONIC) { *time = {*seconds, 0}; return 0; }
  return int(::syscall(SYS_clock_gettime, clock, time));
}
extern "C" int nanosleep(const struct timespec* time, struct timespec* left) {
  if (gate::clock.load()) return 0;
  return int(::syscall(SYS_nanosleep, time, left));
}
