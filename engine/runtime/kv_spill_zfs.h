// Linux ZFS mounts identify a dataset, not a block device. Ask OpenZFS for
// the pool's resolved vdev paths once at startup, without a shell or privileges.
#pragma once

#include "state_private_dir.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sstream>
#include <string>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace crucible::spill_storage {
using ZpoolList = std::vector<std::string> (*)(const std::string&);

inline bool IsZfsStructuralToken(const std::string& name) {
  if (name == "logs" || name == "special" || name == "dedup") return true;
  for (const char* prefix : {"mirror-", "raidz", "draid", "replacing-", "spare-", "indirect-"}) {
    if (name.starts_with(prefix)) return true;
  }
  return false;
}

inline std::vector<std::string> ParseZpool(const std::string& output) {
  std::istringstream rows(output);
  std::string line;
  std::vector<std::string> members;
  if (!std::getline(rows, line)) return {};
  while (std::getline(rows, line)) {
    const auto start = line.find_first_not_of(" \t");
    if (start == line.npos) continue;
    const auto name = line.substr(start, line.find('\t', start) - start);
    if (name == "cache" || name == "spare") break;  // Not write targets.
    if (name.starts_with("/dev/")) members.push_back(name);
    else if (!IsZfsStructuralToken(name)) return {};
  }
  return members;
}

inline pid_t SpawnZpool(std::string& program, std::string& pool, int output) {
  posix_spawn_file_actions_t actions;
  if (posix_spawn_file_actions_init(&actions) != 0) return -1;
  char list[] = "list", flags[] = "-HLPv", opt[] = "-o", name[] = "name";
  char* argv[] = {program.data(), list, flags, opt, name, pool.data(), nullptr};
  char* env[] = {nullptr};
  pid_t pid;
  const bool ok = !posix_spawn_file_actions_adddup2(&actions, output, STDOUT_FILENO) &&
                  !posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0) &&
                  !posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0) &&
                  !posix_spawn_file_actions_addclosefrom_np(&actions, 3) &&
                  !posix_spawn(&pid, program.c_str(), &actions, nullptr, argv, env);
  posix_spawn_file_actions_destroy(&actions);
  return ok ? pid : -1;
}

inline std::vector<std::string> RunZpool(std::string pool, std::string program,
                                         std::chrono::milliseconds timeout = std::chrono::seconds(2)) {
  if (pool.empty() || pool.starts_with('-')) return {};
  constexpr size_t kMaxOutput = 1U << 20;
  std::string output;
  output.reserve(kMaxOutput);
  int pipe[2];
  if (::pipe2(pipe, O_CLOEXEC) != 0) return {};
  StateFd input(pipe[0]);
  const pid_t pid = SpawnZpool(program, pool, pipe[1]);
  ::close(pipe[1]);
  if (pid < 0) return {};

  // EOF does not imply exit. Apply one deadline to the pipe and the child.
  using namespace std::chrono;
  const auto deadline = steady_clock::now() + timeout;
  const auto ready = [&](int fd) {
    if (fd < 0) return false;
    while (true) {
      pollfd pfd{fd, POLLIN, 0};
      const auto left = duration_cast<milliseconds>(deadline - steady_clock::now()).count();
      if (left <= 0) return false;
      const int rc = ::poll(&pfd, 1, static_cast<int>(left));
      if (rc < 0 && errno == EINTR) continue;
      return rc > 0;
    }
  };
  StateFd child(static_cast<int>(::syscall(SYS_pidfd_open, pid, 0)));
  bool complete = false;
  while (output.size() < kMaxOutput && ready(input.Get())) {
    char buf[4096];
    ssize_t count = -1;
    do {
      count = ::read(input.Get(), buf, std::min(sizeof buf, kMaxOutput - output.size()));
    } while (count < 0 && errno == EINTR);
    if (count <= 0) {
      complete = count == 0 && ready(child.Get());
      break;
    }
    output.append(buf, count);
  }
  if (!complete) ::kill(pid, SIGKILL);
  int status;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) return {};
  }
  if (!complete || !WIFEXITED(status) || WEXITSTATUS(status) != 0) return {};
  return ParseZpool(output);
}

inline std::vector<std::string> ListZpool(const std::string& pool) {
  return RunZpool(pool, "/usr/sbin/zpool");
}
}  // namespace crucible::spill_storage
