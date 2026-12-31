// Replays the traces of sibling_counts.qnt against the real StateSiblings::Trim on real folders, files and locks.
// Trim runs on this thread. Each system call that the model names first runs the steps of the other engine that the trace has
// before it. The time stamps of the identity folder and the clock come from the model: one tick is 2 seconds.
#undef _FORTIFY_SOURCE  // the fortified headers define openat too
#include "wire.h"

#include <cstdarg>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <optional>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <engine/runtime/state_siblings.h>

namespace {

namespace fs = std::filesystem;
using crucible::StateFd;
using crucible::StateSiblings;

constexpr const char* kFolder = "2222222222222222-2222222222222222-2222222222222222";
constexpr int64_t kStart = 1'700'000'000, kTickSeconds = 2;

class World {
 public:
  World(const fs::path& root, const wire::Trace& trace)
      : root_(root), folder_(root / kFolder), trace_(trace),
        siblings_(MakeRoot(root), "own", [](const std::string&) {}, /*scan_seconds=*/0) {
    MakeFolder();
    for (int left = trace.front().Int("files"); left; --left) AddFile();
    mtime_ = 0;
  }
  ~World() { fs::remove_all(root_); }

  void Run() {
    Check();
    while (at_ + 1 < trace_.size()) {
      const wire::Step& step = Take();
      if (step.action == "trim") {
        place_ = "clock";
        asked_ = "";
        listed_ = -1;
        running_ = true;
        siblings_.Trim(step.Int("own"), step.Int("need"), kCap, step.Bool("force"));
        running_ = false;
        if (ended_) return;
        place_ = "idle";
        Check();
      } else {
        Other(step);
        Check();
      }
    }
  }

  // The code is before the system call `point`: the last step is complete, and the trace goes on up to the step of this call.
  void Pull(const std::string& point, const std::string& action) {
    if (!running_ || ended_) return;
    running_ = false;  // the calls of the replay itself are not steps
    place_ = point;
    Check();
    for (;;) {
      if (at_ + 1 == trace_.size()) { ended_ = true; return; }  // the trace ends in the middle of a Trim
      const wire::Step& step = Take();
      if (step.action == action) break;
      Other(step);
      Check();
    }
    running_ = true;
  }

  // The hooks of the system calls.
  void OnClock(struct timespec* time) {
    *time = {kStart + now_ * kTickSeconds, 0};
    if (!running_) return;
    Pull("clock", "readClock");
    time->tv_sec = kStart + now_ * kTickSeconds;
    asked_ = "clock";
  }
  bool IsFolder(int fd) const {
    struct stat code{}, mine{};
    return ::syscall(SYS_fstat, fd, &code) == 0 && ::syscall(SYS_newfstatat, AT_FDCWD, folder_.c_str(), &mine, 0) == 0 &&
           code.st_ino == mine.st_ino && code.st_dev == mine.st_dev;
  }
  void BeforeFstat(int fd) {
    if (running_ && asked_ == "clock" && IsFolder(fd)) Pull("stat", "dirStat"), asked_ = "stat";
  }
  void AfterFstat(int fd, struct stat* info) const {
    if (IsFolder(fd)) info->st_mtim = info->st_ctim = {kStart + mtime_ * kTickSeconds, 0};
  }
  void BeforeFlock(int operation) {
    if (!running_) return;
    if ((operation & LOCK_SH) && asked_ == "stat") Pull("test", "lockTest"), asked_ = "test";
    if ((operation & LOCK_EX) && asked_ != "remove") Pull("remove", "remove"), asked_ = "remove";
  }
  // The sizes of a walk that is not whole: each fstatat fails.
  bool Unread(const char* name) const { return running_ && asked_ == "walk" && !whole_ && std::strstr(name, ".state"); }
  void BeforeOpen(int fd, const char* name) {
    if (!running_ || asked_ != "test" || std::strcmp(name, ".") != 0 || !IsFolder(fd)) return;
    Pull("walk", "walk");
    asked_ = "walk";
    whole_ = trace_[at_].Bool("force");
    listed_ = files_;
  }
  // The names and sizes are one step: the next one comes after the last size.
  void AfterNames() { if (running_ && asked_ == "walk" && listed_ == 0) EndOfWalk(); }
  void AfterFileStat(const char* name) {
    if (running_ && asked_ == "walk" && std::strstr(name, ".state") && --listed_ == 0) EndOfWalk();
  }

 private:
  static constexpr uint64_t kCap = 2;

  static StateFd MakeRoot(const fs::path& root) {
    fs::remove_all(root);
    fs::create_directories(root);
    return StateFd(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  }
  void EndOfWalk() {
    Pull("keep", "keepCount");
    asked_ = "keep";
  }
  const wire::Step& Take() {
    const wire::Step& step = trace_.at(++at_);
    wire::At(step);
    return step;
  }
  void Check() { wire::Compare(trace_[at_], State()); }

  // The other engine and the time.
  void Other(const wire::Step& step) {
    const std::string& action = step.action;
    if (action == "tick") {
      ++now_;
    } else if (action == "engineStarts") {
      if (!fs::exists(folder_)) MakeFolder(), files_ = 0, mtime_ = now_;
      hold_.emplace(::open(folder_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
      lock_.emplace(::open((folder_ / ".lock").c_str(), O_RDWR | O_CLOEXEC));
      if (::syscall(SYS_flock, hold_->Get(), LOCK_EX | LOCK_NB) != 0 || ::syscall(SYS_flock, lock_->Get(), LOCK_EX | LOCK_NB) != 0)
        wire::Fail("the other engine does not get its folder");
    } else if (action == "engineWrites") {
      AddFile();
    } else if (action == "engineEvicts") {
      fs::remove(FilePath(newest_ - files_));
      --files_;
      mtime_ = now_;
    } else if (action == "engineStops") {
      hold_.reset();
      lock_.reset();
    } else {
      wire::Fail("the code is at " + place_ + " and does not do this step");
    }
  }
  void MakeFolder() const {
    fs::create_directory(folder_);
    std::ofstream(folder_ / ".lock").flush();
  }
  fs::path FilePath(int number) const { return folder_ / ("file" + std::to_string(number) + ".state"); }
  void AddFile() {
    std::ofstream(FilePath(newest_++)) << "x";  // one byte is one unit of the cap
    ++files_;
    mtime_ = now_;
  }
  std::string State() const {
    std::ostringstream out;
    const bool there = fs::exists(folder_);
    int files = 0;
    if (there)
      for (const auto& item : fs::directory_iterator(folder_)) files += item.path().extension() == ".state";
    out << "at=" << place_ << " now=" << now_ << " folder=" << there << ":" << hold_.has_value() << ":" << files << ":"
        << (there ? mtime_ : 0) << " bytes=" << siblings_.Bytes() << " kept=";
    if (siblings_.walks_.empty()) return out.str() + "none";
    const auto& walk = siblings_.walks_.begin()->second;
    out << (walk.modified_ns / 1'000'000'000 - kStart) / kTickSeconds << ":" << walk.files;
    return out.str();
  }

  fs::path root_, folder_;
  const wire::Trace& trace_;
  size_t at_ = 0;
  std::string place_ = "idle";  // the pc of the model
  std::string asked_;           // the last call of this scan that a step had
  bool running_ = false, ended_ = false, whole_ = true;
  int now_ = 0, mtime_ = 0, files_ = 0, newest_ = 0, listed_ = -1;
  std::optional<StateFd> hold_, lock_;
  StateSiblings siblings_;
};

World* world = nullptr;

}  // namespace

extern "C" int fstat(int fd, struct stat* info) noexcept {
  if (world) world->BeforeFstat(fd);
  const int result = int(::syscall(SYS_fstat, fd, info));
  if (result == 0 && world) world->AfterFstat(fd, info);
  return result;
}
extern "C" int fstatat(int folder, const char* name, struct stat* info, int flags) noexcept {
  const bool unread = world && world->Unread(name);
  const int result = unread ? -1 : int(::syscall(SYS_newfstatat, folder, name, info, flags));
  const int saved = unread ? EIO : errno;
  if (world) world->AfterFileStat(name);
  errno = saved;
  return result;
}
extern "C" int flock(int fd, int operation) noexcept {
  if (world) world->BeforeFlock(operation);
  return int(::syscall(SYS_flock, fd, operation));
}
extern "C" int openat(int folder, const char* name, int flags, ...) {
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list list;
    va_start(list, flags);
    mode = va_arg(list, mode_t);
    va_end(list);
  }
  if (world) world->BeforeOpen(folder, name);
  return int(::syscall(SYS_openat, folder, name, flags, mode));
}
extern "C" struct dirent* readdir(DIR* folder) {
  static const auto real = reinterpret_cast<struct dirent* (*)(DIR*)>(::dlsym(RTLD_NEXT, "readdir"));
  struct dirent* const entry = real(folder);
  const int saved = errno;
  if (!entry && world) world->AfterNames();
  errno = saved;
  return entry;
}
extern "C" int clock_gettime(clockid_t clock, struct timespec* time) noexcept {
  const int result = int(::syscall(SYS_clock_gettime, clock, time));
  if (result == 0 && clock == CLOCK_REALTIME && world) world->OnClock(time);
  return result;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  ::umask(077);
  const fs::path root = fs::path(argv[1]) / "state";
  return wire::Main("sibling_counts", [&](const wire::Trace& trace) {
    wire::At(trace.front());
    World one(root, trace);
    world = &one;
    one.Run();
    world = nullptr;
  });
}
