// Hooks for the system calls of tap_segment_writer.h, and the steps that replay.py writes. Include this file first, and in one
// translation unit only: these definitions come before the ones of the C library.
#pragma once
#undef _FORTIFY_SOURCE  // the fortified headers define some of these calls too
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace wire {

struct Step {
  std::string trace, action, state;
  int number = 0;
  std::map<std::string, std::string> picks;
  const std::string& Str(const std::string& name) const { return picks.at(name); }
  int Int(const std::string& name) const { return std::stoi(picks.at(name)); }
  bool Bool(const std::string& name) const { return picks.at(name) == "true"; }
};
using Trace = std::vector<Step>;

inline std::string where = "start";
[[noreturn]] inline void Fail(const std::string& what) {
  std::cerr << "MISMATCH " << where << ": " << what << std::endl;
  std::_Exit(42);
}
inline void Compare(const Step& step, const std::string& code) {
  if (step.state != code) Fail("\n  model " + step.state + "\n  code  " + code);
}

// The input of a replay: "record TAB size TAB tag TAB hex" gives the bytes of a record as tools/spec_train/segment.py makes them,
// "bound TAB name TAB number" gives a bound of the model, and "step TAB trace TAB number TAB action TAB picks TAB state" is one step.
struct Input {
  std::map<std::pair<int, int>, std::string> records;
  std::map<std::string, uint64_t> bounds;
  std::vector<Trace> traces;
};
inline Input Read(std::istream& in) {
  Input input;
  for (std::string line; std::getline(in, line);) {
    std::vector<std::string> field;
    std::istringstream fields(line);
    for (std::string text; std::getline(fields, text, '\t');) field.push_back(text);
    if (field.at(0) == "record") {
      std::string bytes;
      for (size_t i = 0; i < field.at(3).size(); i += 2) bytes.push_back(char(std::stoi(field[3].substr(i, 2), nullptr, 16)));
      input.records[{std::stoi(field.at(1)), std::stoi(field.at(2))}] = bytes;
    } else if (field[0] == "bound") {
      input.bounds[field.at(1)] = std::stoull(field.at(2));
    } else {
      Step step{field.at(1), field.at(3), field.at(5), std::stoi(field.at(2)), {}};
      std::istringstream words(field.at(4));
      for (std::string word; words >> word;) step.picks[word.substr(0, word.find('='))] = word.substr(word.find('=') + 1);
      if (step.number == 0) input.traces.emplace_back();
      input.traces.back().push_back(std::move(step));
    }
  }
  if (input.traces.size() < 100) Fail("too few traces");
  return input;
}

// Runs each trace in its own folder and prints how often each action ran.
template <class World>
int Main(const std::string& model, const std::filesystem::path& scratch) {
  const Input input = Read(std::cin);
  std::map<std::string, size_t> actions;
  size_t steps = 0;
  for (const Trace& trace : input.traces) {
    World world(scratch / trace.front().trace, input);
    try {
      for (const Step& step : trace) {
        where = step.trace + " step " + std::to_string(step.number) + " " + step.action;
        if (step.number > 0) {
          world.Do(step);
          ++steps, ++actions[step.action];
        }
        Compare(step, world.State());
      }
      world.End();
    } catch (const std::exception& error) {
      Fail(std::string("the code threw: ") + error.what());
    }
  }
  std::cout << model << ": " << input.traces.size() << " traces, " << steps << " steps, the code agrees at each step\n ";
  for (const auto& [action, count] : actions) std::cout << " " << action << "=" << count;
  std::cout << std::endl;
  return 0;
}

inline std::string Bytes(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}
inline void PutBytes(const std::filesystem::path& path, const std::string& bytes) {
  std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
}

}  // namespace wire

namespace hooks {

enum class Op { Open, Mkdir, Write, DataSync, Sync, Truncate, Rename, Unlink };
struct Call {
  Op op;
  int fd;            // the open file, or the folder of the name
  std::string name;  // the last part of the path
  size_t size;       // of a write or a truncate; for an open: the flags
  uint64_t offset;
};
struct Verdict {
  int error = 0;            // this errno takes the place of the call
  size_t limit = SIZE_MAX;  // a write gets not more than these bytes
};

// The calls of a thread with a listener. After dead = true the process of the model is gone: no call has an effect.
struct Listener {
  bool dead = false;
  virtual ~Listener() = default;
  virtual Verdict Before(const Call& call) = 0;
  virtual void After(const Call&, long) {}
};
inline thread_local Listener* listener = nullptr;

inline std::string NameOf(int fd) {
  char path[4096];
  const ssize_t n = ::readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), path, sizeof(path));
  std::string whole(path, n > 0 ? size_t(n) : 0);
  constexpr std::string_view kRemoved = " (deleted)";  // the kernel adds it for a file that has no name now
  if (whole.ends_with(kRemoved)) whole.resize(whole.size() - kRemoved.size());
  return whole.substr(whole.rfind('/') + 1);
}

template <class Real>
long Run(Op op, int fd, const char* name, size_t size, uint64_t offset, Real real) {
  Listener* const now = std::exchange(listener, nullptr);  // the calls of the listener itself pass
  if (!now) return real(size);
  struct Restore {
    Listener* now;
    ~Restore() { listener = now; }
  } restore{now};
  const Call call{op, fd, name ? name : NameOf(fd), size, offset};
  const Verdict verdict = now->dead ? Verdict{EIO} : now->Before(call);
  if (now->dead || verdict.error) {
    errno = verdict.error ? verdict.error : EIO;
    return -1;
  }
  const long result = real(op == Op::Write ? std::min(size, verdict.limit) : size);
  const int saved = errno;
  now->After(call, result);
  errno = saved;
  return result;
}

}  // namespace hooks

extern "C" int openat(int dir, const char* name, int flags, ...) {
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list list;
    va_start(list, flags);
    mode = va_arg(list, mode_t);
    va_end(list);
  }
  return int(hooks::Run(hooks::Op::Open, dir, name, size_t(flags), 0,
                        [&](size_t) { return ::syscall(SYS_openat, dir, name, flags, mode); }));
}
extern "C" int mkdirat(int dir, const char* name, mode_t mode) noexcept {
  return int(hooks::Run(hooks::Op::Mkdir, dir, name, 0, 0, [&](size_t) { return ::syscall(SYS_mkdirat, dir, name, mode); }));
}
extern "C" ssize_t pwrite(int fd, const void* data, size_t size, off_t offset) {
  return hooks::Run(hooks::Op::Write, fd, nullptr, size, uint64_t(offset),
                    [&](size_t n) { return ::syscall(SYS_pwrite64, fd, data, n, offset); });
}
extern "C" int fdatasync(int fd) {
  return int(hooks::Run(hooks::Op::DataSync, fd, nullptr, 0, 0, [&](size_t) { return ::syscall(SYS_fdatasync, fd); }));
}
extern "C" int fsync(int fd) {
  return int(hooks::Run(hooks::Op::Sync, fd, nullptr, 0, 0, [&](size_t) { return ::syscall(SYS_fsync, fd); }));
}
extern "C" int ftruncate(int fd, off_t size) noexcept {
  return int(hooks::Run(hooks::Op::Truncate, fd, nullptr, size_t(size), 0,
                        [&](size_t n) { return ::syscall(SYS_ftruncate, fd, n); }));
}
extern "C" int renameat(int from, const char* old_name, int to, const char* name) noexcept {
  return int(hooks::Run(hooks::Op::Rename, to, name, 0, 0,
                        [&](size_t) { return ::syscall(SYS_renameat, from, old_name, to, name); }));
}
extern "C" int unlinkat(int dir, const char* name, int flags) noexcept {
  return int(hooks::Run(hooks::Op::Unlink, dir, name, 0, 0, [&](size_t) { return ::syscall(SYS_unlinkat, dir, name, flags); }));
}
