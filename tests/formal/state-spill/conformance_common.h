// Shared parts of the conformance replay: ITF traces, failures, and the store set-up.
#pragma once
#include "syscall_gate.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <semaphore.h>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
// The replay compares the private state of the store with the model. All standard headers come before this line.
// <...>: replay.py gives the folder of the headers with -I, so code_mutants.py can give a changed copy.
#define private public
#include <kv_spill_io.h>
#include <kv_spill_policy.h>
#undef private

namespace replay {

using crucible::KvPagePool;
using crucible::KvPagePoolConfig;
using crucible::PageKey;
using crucible::nemochonk::KvPageSpillStore;
using crucible::nemochonk::SpillStoreConfig;

inline std::string where;  // the trace and the step, for each message

[[noreturn]] inline void Fail(const std::string& what) {
  std::cerr << "MISMATCH " << where << ": " << what << std::endl;
  std::_Exit(1);
}
template <class T>
void Expect(const std::string& what, const T& model, const T& code) {
  if (model == code) return;
  std::ostringstream text;
  text << what << ": the model has " << model << ", the code has " << code;
  Fail(text.str());
}
inline bool WaitFor(sem_t& sem) {
  struct timespec until{};
  ::syscall(SYS_clock_gettime, CLOCK_REALTIME, &until);
  until.tv_sec += 60;
  int result;
  while ((result = ::sem_timedwait(&sem, &until)) != 0 && errno == EINTR) {}
  return result == 0;
}

// One thread or one process under control. It stops at a gate before each step, and the replay lets one go at a time.
struct Gate {
  sem_t arrive, go;
  char at[16] = "";  // a pc of the model
  explicit Gate(bool shared) { ::sem_init(&arrive, shared, 0); ::sem_init(&go, shared, 0); }
  ~Gate() { ::sem_destroy(&arrive); ::sem_destroy(&go); }
  Gate(const Gate&) = delete;
  bool At(std::string_view gate) const { return at == gate; }
  void Set(const char* gate) { std::snprintf(at, sizeof at, "%s", gate); }
  void Stop(const char* gate) {
    Set(gate);
    ::sem_post(&arrive);
    while (::sem_wait(&go) != 0) {}
  }
  void Arrive() { if (!WaitFor(arrive)) Fail(std::string("no next gate after ") + at); }
  void Go() { ::sem_post(&go); Arrive(); }
  // A killed process can leave a post.
  void Drain() { for (sem_t* sem : {&arrive, &go}) while (::sem_trywait(sem) == 0) {} }
};
// Memory that a child process shares with the replay.
template <class T>
T* MakeShared() {
  void* at = ::mmap(nullptr, sizeof(T), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (at == MAP_FAILED) Fail("mmap");
  return new (at) T();
}
template <class T>
void FreeShared(T* shared) { shared->~T(); ::munmap(shared, sizeof(T)); }
// The child ends with the replay, also when the replay stops at a mismatch.
inline pid_t ForkChild() {
  const pid_t child = ::fork();
  if (child < 0) Fail("fork");
  if (child == 0) ::prctl(PR_SET_PDEATHSIG, SIGKILL);
  return child;
}
inline void KillAndWait(pid_t& pid) {
  if (!pid) return;
  ::kill(pid, SIGKILL);
  ::waitpid(pid, nullptr, 0);
  pid = 0;
}
// The process has flock on this inode. From fdinfo, because /proc/locks can leave out a lock that stays while other programs
// change their locks.
inline bool HoldsFlock(pid_t process, ino_t inode, std::string_view mode) {
  for (const auto& fd : std::filesystem::directory_iterator("/proc/" + std::to_string(process) + "/fdinfo")) {
    std::ifstream in(fd.path());
    for (std::string line; std::getline(in, line);) {
      std::istringstream words(line);
      std::string label, number, kind, advisory, access, pid, file;
      words >> label >> number >> kind >> advisory >> access >> pid >> file;
      if (label == "lock:" && kind == "FLOCK" && access == mode && file.ends_with(":" + std::to_string(inode))) return true;
    }
  }
  return false;
}
inline void MakeRoot(const std::filesystem::path& root) {
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  std::filesystem::permissions(root, std::filesystem::perms::owner_all);
}

// One JSON value. The accessors read the ITF forms: #bigint, #map and #set.
class Json {
 public:
  static Json Parse(std::string_view text) {
    size_t at = 0;
    return Value(text, at);
  }
  const Json& at(const std::string& key) const {
    const auto found = fields_.find(key);
    if (found == fields_.end()) Fail("the trace has no field " + key);
    return found->second;
  }
  bool Has(const std::string& key) const { return fields_.contains(key); }
  int64_t Int() const { return std::stoll(at("#bigint").text_); }
  const std::string& Str() const { return text_; }
  bool Bool() const { return text_ == "true"; }
  const std::vector<Json>& List() const { return items_; }
  const std::vector<Json>& Set() const { return at("#set").items_; }
  std::vector<std::pair<Json, Json>> Pairs() const {
    std::vector<std::pair<Json, Json>> pairs;
    for (const Json& item : at("#map").items_) pairs.emplace_back(item.items_.at(0), item.items_.at(1));
    return pairs;
  }
  const Json& Get(const Json& key) const {
    for (const Json& item : at("#map").items_)
      if (item.items_.at(0).Same(key)) return item.items_.at(1);
    Fail("the trace has no map key");
  }
  const Json& Get(const std::string& key) const {
    for (const Json& item : at("#map").items_)
      if (item.items_.at(0).text_ == key) return item.items_.at(1);
    Fail("the trace has no map key " + key);
  }

 private:
  bool Same(const Json& other) const {
    return Has("#bigint") ? other.Has("#bigint") && Int() == other.Int() : text_ == other.text_;
  }
  static void Space(std::string_view s, size_t& at) { while (at < s.size() && std::isspace(uint8_t(s[at]))) ++at; }
  static std::string Text(std::string_view s, size_t& at) {
    std::string out;
    for (++at; s.at(at) != '"'; ++at) {
      if (s[at] == '\\') ++at;
      out.push_back(s.at(at));
    }
    ++at;
    return out;
  }
  static Json Value(std::string_view s, size_t& at) {
    Json out;
    Space(s, at);
    if (s.at(at) == '"') {
      out.text_ = Text(s, at);
    } else if (s[at] == '{' || s[at] == '[') {
      const bool object = s[at++] == '{';
      for (Space(s, at); s.at(at) != '}' && s[at] != ']'; Space(s, at)) {
        if (s[at] == ',') { ++at; continue; }
        if (object) {
          std::string key = Text(s, at);
          Space(s, at);
          ++at;  // ':'
          out.fields_.emplace(std::move(key), Value(s, at));
        } else {
          out.items_.push_back(Value(s, at));
        }
      }
      ++at;
    } else {
      while (at < s.size() && !std::strchr(",]} \n", s[at])) out.text_.push_back(s[at++]);
    }
    return out;
  }
  std::string text_;
  std::vector<Json> items_;
  std::map<std::string, Json> fields_;
};

struct Trace {
  std::string name;
  std::vector<Json> states;
  const std::string& Action(size_t i) const { return states.at(i).at("mbt::actionTaken").Str(); }
  const Json& Pick(size_t i, const std::string& name) const {
    const Json& pick = states.at(i).at("mbt::nondetPicks").at(name);
    if (pick.at("tag").Str() != "Some") Fail("the trace has no pick " + name);
    return pick.at("value");
  }
};
// The .itf.jsonl.gz file of fv.mjs traces: one ITF document per line.
inline std::vector<Trace> ReadTraces(const std::string& path) {
  FILE* pipe = ::popen(("gzip -dc '" + path + "'").c_str(), "r");
  if (!pipe) Fail("gzip");
  std::string text;
  std::vector<char> block(1 << 16);
  for (size_t n; (n = std::fread(block.data(), 1, block.size(), pipe)) > 0;) text.append(block.data(), n);
  if (::pclose(pipe) != 0) Fail("cannot read " + path);
  std::vector<Trace> traces;
  std::istringstream lines(text);
  for (std::string line; std::getline(lines, line);) {
    const Json document = Json::Parse(line);
    const Json& meta = document.at("#meta");
    Trace trace;
    trace.name = meta.Has("witness") ? meta.at("witness").Str() : "trace " + meta.at("index").Str();
    trace.states = document.at("states").List();
    traces.push_back(std::move(trace));
  }
  return traces;
}

inline std::string IdentityName(const std::string& id) {
  return KvPageSpillStore::IdentityDirName(KvPageSpillStore::ComputeRuntimeIdentity(id));
}
inline PageKey Key(uint32_t tag) {
  PageKey key{};
  std::memcpy(key.prefix_block_hash.data(), &tag, sizeof tag);
  return key;
}
inline SpillStoreConfig Config(const std::filesystem::path& root, const std::string& id, uint64_t cap, uint64_t payload) {
  SpillStoreConfig config;
  config.state_dir = root.string();
  config.max_disk_bytes = cap;
  config.page_payload_bytes = payload;
  config.runtime_identity = KvPageSpillStore::ComputeRuntimeIdentity(id);
  config.sibling_scan_seconds = 60;  // the default
  config.log = [](const std::string&) {};
  return config;
}

}  // namespace replay
