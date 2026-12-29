// The serve line of the CPU fake library (tests only): crucible_serve_* relays the batch-v1 loop to a child process, so
// that a host's tests (the Rust server) run the real protocol on the CPU, for example with
// server/tests/fake_batch_engine.py. The product library (engine_ffi.hip) runs the loop in process and needs no Python.
// The child: /bin/sh runs the shell command FAKE_SERVE_COMMAND with the arguments serve CKPT ARGS... (kChildScript),
// with its stdin and stdout on one Unix socket (MSG_NOSIGNAL: a closed child cannot raise SIGPIPE in the host) and the
// host's stderr and environment.
// Differences from the in-process loop, both from the pipe:
// - A line that the child writes after a command's batch_end (the error of a failed prompt end) reaches the sink with
//   the next call, as the Python server reads it with the next command.
// - The end of the child shows at the next call: the command after a poisoning one returns CRUCIBLE_E_POISONED.
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "backend.h"
#include "../switches.h"

namespace crucible::ffi {
namespace {

constexpr int kLineTimeoutMs = 120000;            // a fake engine that sends no line this long is stuck: kill it
constexpr int kReapSeconds = 30;                  // the wait for a child after its input ended, before SIGKILL
constexpr size_t kMaxRelayLineBytes = size_t(16) << 20;  // cap buffered line size to avoid unbounded memory growth

class ScopedFd {
 public:
  explicit ScopedFd(int fd = -1) noexcept : fd_(fd) {}
  ~ScopedFd() { Reset(); }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;

  int Get() const noexcept { return fd_; }
  int Release() noexcept { return std::exchange(fd_, -1); }
  void Reset(int fd = -1) noexcept {
    if (fd_ >= 0) close(fd_);
    fd_ = fd;
  }

 private:
  int fd_ = -1;
};

class ScopedSpawnFileActions {
 public:
  ScopedSpawnFileActions() {
    const int rc = posix_spawn_file_actions_init(&actions_);
    if (rc != 0)
      throw ServeEnded(CRUCIBLE_E_ENGINE, 1, std::string("posix_spawn_file_actions_init: ") + std::strerror(rc));
  }
  ~ScopedSpawnFileActions() { posix_spawn_file_actions_destroy(&actions_); }
  ScopedSpawnFileActions(const ScopedSpawnFileActions&) = delete;
  ScopedSpawnFileActions& operator=(const ScopedSpawnFileActions&) = delete;

  void AddDup2(int fd, int newfd) {
    const int rc = posix_spawn_file_actions_adddup2(&actions_, fd, newfd);
    if (rc != 0)
      throw ServeEnded(CRUCIBLE_E_ENGINE, 1, std::string("posix_spawn_file_actions_adddup2: ") + std::strerror(rc));
  }

  posix_spawn_file_actions_t* Get() noexcept { return &actions_; }

 private:
  posix_spawn_file_actions_t actions_{};
};

// The shell reads FAKE_SERVE_COMMAND, not this library: engine/switches.h is the engine's only environment reader
// (tests/test_switch_ratchet.py). eval keeps the shell syntax of the command (quotes). No command: exit 2, the CLI's
// status of a bad switch.
constexpr const char* kChildScript =
    "[ -n \"$FAKE_SERVE_COMMAND\" ] || { echo 'the fake serve line needs FAKE_SERVE_COMMAND (for example python3 "
    "tests/fake_batch_engine.py)' >&2; exit 2; }; eval \"exec $FAKE_SERVE_COMMAND \\\"\\$@\\\"\"";

std::string ErrnoText(const char* what) { return std::string(what) + ": " + std::strerror(errno); }

// The "event" value of a JSON event line ("" when the line has none). The engine and the Python fake both write it as
// the first key; the fake writes a space after the colon.
std::string EventName(const std::string& line) {
  size_t at = 0;
  const auto space = [&] {
    while (at < line.size() && (line[at] == ' ' || line[at] == '\t')) ++at;
  };
  const auto take = [&](std::string_view text) {
    space();
    if (line.compare(at, text.size(), text) != 0) return false;
    at += text.size();
    return true;
  };
  if (!take("{") || !take("\"event\"") || !take(":") || !take("\"")) return std::string();
  const size_t end = line.find('"', at);
  return end == std::string::npos ? std::string() : line.substr(at, end - at);
}

int32_t StartStatus(int exit_status) {
  if (exit_status == 4) return CRUCIBLE_E_REFUSED;
  if (exit_status == 2) return CRUCIBLE_E_CONFIG;
  return CRUCIBLE_E_ENGINE;
}

class RelayServe final : public ServeBackend {
 public:
  explicit RelayServe(LineSink sink) : sink_(std::move(sink)) {}

  // A failure throws; the destructor then ends the child.
  void Start(const ServeConfig& config) {
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds) != 0)
      throw ServeEnded(CRUCIBLE_E_ENGINE, 1, ErrnoText("socketpair"));
    ScopedFd parent_fd(fds[0]);
    ScopedFd child_fd(fds[1]);
    std::vector<std::string> words = {"/bin/sh", "-c", kChildScript, "crucible-serve-relay", "serve", config.checkpoint};
    words.insert(words.end(), config.args.begin(), config.args.end());
    std::vector<char*> argv;
    argv.reserve(words.size() + 1);
    for (auto& word : words) argv.push_back(word.data());
    argv.push_back(nullptr);
    ScopedSpawnFileActions actions;
    // dup2 clears close-on-exec on the copies; the original child_fd closes at the exec.
    actions.AddDup2(child_fd.Get(), 0);
    actions.AddDup2(child_fd.Get(), 1);
    pid_t spawned_pid = -1;
    const int spawned =
        posix_spawn(&spawned_pid, "/bin/sh", actions.Get(), nullptr, argv.data(), crucible::SwitchEnvironment());
    child_fd.Reset();
    if (spawned != 0) {
      throw ServeEnded(CRUCIBLE_E_ENGINE, 1, std::string("posix_spawn: ") + std::strerror(spawned));
    }
    fd_ = parent_fd.Release();
    pid_ = spawned_pid;
    // The start: every line up to the ready event (an admission refusal comes before the child exits with 4).
    std::string line;
    while (ReadLine(line)) {
      sink_(line);
      if (EventName(line) == "ready") return;
    }
    const int exit_status = Reap();
    throw ServeEnded(StartStatus(exit_status), exit_status,
                     "the relayed engine exited with status " + std::to_string(exit_status) + " before its ready event");
  }

  ~RelayServe() override {
    if (fd_ >= 0) close(fd_);  // the child reads the end of its input
    if (pid_ > 0) Reap();
  }

  std::optional<int> Command(std::string_view command) override {
    std::string text(command);
    text += '\n';
    for (size_t sent = 0; sent < text.size();) {
      const ssize_t n = send(fd_, text.data() + sent, text.size() - sent, MSG_NOSIGNAL);
      if (n > 0) {
        sent += size_t(n);
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else if (n < 0 && (errno == EPIPE || errno == ECONNRESET)) {
        break;  // the child ended: its last lines and its exit status follow
      } else {
        throw ServeEnded(CRUCIBLE_E_ENGINE, 1, ErrnoText("send to the relayed engine"));
      }
    }
    std::string line;
    while (ReadLine(line)) {
      sink_(line);
      if (EventName(line) == "batch_end") return std::nullopt;
    }
    return Reap();
  }

  int Finish() override {
    if (shutdown(fd_, SHUT_WR) != 0 && errno != ENOTCONN) throw ServeEnded(CRUCIBLE_E_ENGINE, 1, ErrnoText("shutdown"));
    std::string line;
    while (ReadLine(line)) sink_(line);
    return Reap();
  }

 private:
  [[noreturn]] void AbortOversizedLine() {
    if (pid_ > 0) kill(pid_, SIGKILL);
    const int exit_status = Reap();
    throw ServeEnded(CRUCIBLE_E_ENGINE, exit_status ? exit_status : 1,
                     "the relayed engine line exceeded the 16 MiB limit");
  }

  // The next line without its newline; false at the end of the child's output.
  bool ReadLine(std::string& line) {
    for (;;) {
      const size_t newline = buffer_.find('\n');
      if (newline != std::string::npos) {
        if (newline > kMaxRelayLineBytes) AbortOversizedLine();
        line.assign(buffer_, 0, newline);
        buffer_.erase(0, newline + 1);
        return true;
      }
      if (eof_) {
        if (buffer_.empty()) return false;
        if (buffer_.size() > kMaxRelayLineBytes) AbortOversizedLine();
        line.swap(buffer_);  // a last line without a newline is still a line (serve_line.h)
        buffer_.clear();
        return true;
      }
      pollfd wait{fd_, POLLIN, 0};
      const int ready = poll(&wait, 1, kLineTimeoutMs);
      if (ready < 0 && errno == EINTR) continue;
      if (ready < 0) throw ServeEnded(CRUCIBLE_E_ENGINE, 1, ErrnoText("poll"));
      if (ready == 0) {
        if (pid_ > 0) kill(pid_, SIGKILL);
        const int exit_status = Reap();
        throw ServeEnded(CRUCIBLE_E_ENGINE, exit_status, "the relayed engine sent no line for 120 s; it was killed");
      }
      char block[65536];
      const ssize_t n = recv(fd_, block, sizeof block, 0);
      if (n > 0) {
        const void* nl = std::memchr(block, '\n', size_t(n));
        const size_t prefix = nl ? size_t(static_cast<const char*>(nl) - block) : size_t(n);
        if (prefix > kMaxRelayLineBytes || buffer_.size() > kMaxRelayLineBytes - prefix) AbortOversizedLine();
        buffer_.append(block, size_t(n));
      } else if (n == 0 || errno == ECONNRESET) {
        eof_ = true;
      } else if (errno != EINTR) {
        throw ServeEnded(CRUCIBLE_E_ENGINE, 1, ErrnoText("recv from the relayed engine"));
      }
    }
  }

  // Waits for the child (SIGKILL after kReapSeconds) and returns its exit status as a shell shows it.
  int Reap() {
    if (pid_ <= 0) return exit_status_;
    int status = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kReapSeconds);
    for (;;) {
      const pid_t done = waitpid(pid_, &status, WNOHANG);
      if (done == pid_) break;
      if (done < 0 && errno != EINTR) {
        pid_ = -1;
        exit_status_ = 1;
        return exit_status_;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        kill(pid_, SIGKILL);
        while (waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    pid_ = -1;
    exit_status_ = WIFEXITED(status) ? WEXITSTATUS(status) : WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 1;
    return exit_status_;
  }

  LineSink sink_;
  pid_t pid_ = -1;
  int fd_ = -1;
  std::string buffer_;
  bool eof_ = false;
  int exit_status_ = 1;
};

}  // namespace

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  auto relay = std::make_unique<RelayServe>(std::move(sink));
  relay->Start(config);
  return relay;
}

}  // namespace crucible::ffi
