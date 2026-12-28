// Replays traces of pluginShutdownPass.qnt against a real plugin library. The driver has the part of the Rust link
// (rust/crucible-server/src/cli/plugin_link.rs and rust/crucible-ffi/src/plugin.rs): dlopen, the handshake, one owner
// thread, the Stop message, the join count and dlclose. Behind the C ABI all code is the engine's own, but for the
// device and the trunk weights (probe_plugin.cc). replay.py builds both, writes the traces to stdin and checks that
// the Rust text still has the steps that this driver copies.
//
// Usage: conformance PLAIN.so RESIDENT.so < traces
#include <dlfcn.h>
#include <link.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <thread>

#include "../../../engine/ffi/crucible_plugin_v1.h"
#include "probe_gate.h"

namespace {
using Fields = std::map<std::string, std::string>;

std::string context;  // the trace and the step, for each message

[[noreturn]] void Fail(const std::string& text) {
  std::fprintf(stderr, "FAIL %s: %s\n", context.c_str(), text.c_str());
  std::fflush(stderr);
  std::_Exit(1);
}
void Expect(bool ok, const std::string& text) {
  if (!ok) Fail(text);
}
template <class T>
void Same(const T& real, const T& model, const std::string& what) {
  if (real == model) return;
  std::ostringstream out;
  out << what << ": the code has " << real << ", the model has " << model;
  Fail(out.str());
}

std::vector<int> Numbers(const std::string& text) {
  std::vector<int> out;
  std::stringstream in(text);
  for (std::string item; std::getline(in, item, ',');)
    if (!item.empty()) out.push_back(std::stoi(item));
  return out;
}
std::string Join(const std::vector<int>& values) {
  std::string out;
  for (const int v : values) out += (out.empty() ? "" : ",") + std::to_string(v);
  return out;
}

bool LibraryMapped(const std::string& path) {
  struct Search { const std::string& path; bool found; } search{path, false};
  dl_iterate_phdr([](dl_phdr_info* info, size_t, void* data) {
    auto& s = *static_cast<Search*>(data);
    s.found |= s.path == info->dlpi_name;
    return 0;
  }, &search);
  return search.found;
}

struct Message {
  bool stop = false;
  std::string line;
};

class Link {
 public:
  Link(std::string path, bool resident) : path_(std::move(path)), resident_(resident) {
    library_ = dlopen(path_.c_str(), RTLD_NOW | RTLD_LOCAL | (resident ? RTLD_NODELETE : 0));  // plugin.rs:73-94
    if (!library_) Fail(std::string("dlopen: ") + dlerror());
    const auto entry = reinterpret_cast<crucible_plugin_v1_fn>(dlsym(library_, "crucible_plugin_v1"));
    Expect(entry != nullptr, "the plugin has no entry point");
    table_.struct_size = sizeof(table_);
    Same(int(entry(&table_)), int(CRUCIBLE_OK), "the handshake");
    Same(std::string(table_.family_name), std::string("probe"), "the family");
    ++unjoined;  // plugin_link.rs:25
    thread_ = std::thread([this] { Own(); });
    Await("start");
  }

  // The owner thread runs to its next stop.
  void Go() {
    std::lock_guard lock(gate.mutex);
    gate.at.clear();
    gate.moved.notify_all();
  }
  void Await(const std::string& point) {
    std::unique_lock lock(gate.mutex);
    if (!gate.moved.wait_for(lock, std::chrono::seconds(20), [&] { return !gate.at.empty(); }))
      Fail("the owner thread did not reach a stop; the model has " + point);
    Same(gate.at, point, "the place of the owner thread");
  }
  void Send(Message message) {
    std::lock_guard lock(gate.mutex);
    queue_.push_back(std::move(message));
    gate.moved.notify_all();
  }
  void JoinThread() {
    if (!thread_.joinable()) return;
    thread_.join();
    --unjoined;  // plugin_link.rs:36
  }

  // The end of a trace: the thread runs to its end and nothing may be left.
  void Finish() {
    {
      std::lock_guard lock(gate.mutex);
      gate.free_run = true;
      gate.at.clear();
      queue_.push_back({true, {}});
      gate.moved.notify_all();
    }
    JoinThread();
    Same(gate.live_engines + gate.live_sessions + gate.live_backends, 0, "objects that the plugin left");
    Expect(done, "the owner thread ended without its done event");
    CheckFaults();
    if (resident_) {
      // The server never closes a resident library (plugin.rs:80, 227). This close checks the rule of the platform.
      Expect(dlclose(library_) == 0, "dlclose failed");
      Expect(LibraryMapped(path_), "RTLD_NODELETE did not keep the library");
      return;
    }
    // The last thread_local destructor has run, so the next close unmaps the library.
    void* const again = dlopen(path_.c_str(), RTLD_NOW | RTLD_LOCAL);
    Expect(again != nullptr && dlclose(again) == 0, "the library cannot be opened again");
    Expect(!LibraryMapped(path_), "a reference to the library is left");
  }
  void CheckFaults() {
    std::lock_guard lock(gate.mutex);
    if (!gate.faults.empty()) Fail(gate.faults.front());
  }

  ProbeGate gate;
  std::string mode = "run";
  std::map<int, int> tokens, paused, ended;
  int errors = 0, unjoined = 0;
  bool has_serve = false, poisoned = false, done = false, mapped_after_close = true;

 private:
  static void Line(const char* text, size_t length, void* user) {
    auto& self = *static_cast<Link*>(user);
    const std::string line(text, length);
    const auto id = line.find("\"request_id\":");
    const int request = id == std::string::npos ? 0 : std::atoi(line.c_str() + id + 13);
    if (line.starts_with(R"({"event":"token")")) ++self.tokens[request];
    if (line.starts_with(R"({"event":"paused")")) ++self.paused[request];
    if (line.starts_with(R"({"event":"done")")) ++self.ended[request];
    if (line.starts_with(R"({"event":"error")")) ++self.errors;
  }

  Message Next() {
    std::unique_lock lock(gate.mutex);
    gate.moved.wait(lock, [&] { return !queue_.empty(); });
    Message message = std::move(queue_.front());
    queue_.pop_front();
    return message;
  }

  // The body of the owner thread, in the order of plugin_link.rs:342-412.
  void Own() {
    gate.Stop("start");
    const std::string address = std::to_string(reinterpret_cast<uintptr_t>(&gate));
    const char* const args[] = {"--streams", "4", "--gate", address.c_str(), "--mode", mode.c_str()};
    const crucible_serve_cfg_t config{sizeof(crucible_serve_cfg_t), "probe", args, std::size(args)};
    crucible_serve_t* serve = nullptr;
    int32_t exit_status = -1;
    const int32_t rc = table_.serve_start(&config, &Line, this, &serve, &exit_status);
    if ((rc == CRUCIBLE_OK) != (serve != nullptr)) Fail("serve_start: the status and the handle do not agree");
    if (serve) {
      has_serve = true;
      while (true) {
        gate.Stop("idle");
        const Message message = Next();
        if (message.stop) break;  // plugin_link.rs:393-401
        if (table_.serve_command(serve, message.line.data(), message.line.size()) != CRUCIBLE_OK) {
          poisoned = true;
          break;  // plugin_link.rs:389-391
        }
      }
      gate.Stop("stop");
      const int32_t stopped = table_.serve_stop(serve, &exit_status);
      Expect((stopped == CRUCIBLE_OK) == !poisoned && (exit_status == 0) == !poisoned, "the exit status of the stop");
    }
    gate.Stop("arc");  // plugin.rs:244-249: the library reference goes after the handle
    if (!resident_) {
      Expect(dlclose(library_) == 0, "dlclose failed");
      mapped_after_close = LibraryMapped(path_);
    }
    gate.Stop("guard");  // plugin_link.rs:275-288
    done = true;
    gate.Stop("tls");
  }

  std::string path_;
  bool resident_;
  void* library_ = nullptr;
  crucible_plugin_v1_t table_{};
  std::deque<Message> queue_;
  std::thread thread_;
};

std::string OpenLine(int request) {
  // 64 rows fill one page, so the first decode row of the request needs the next page.
  std::string ids = std::to_string(request);
  for (int i = 1; i < 64; ++i) ids += ",3";
  return R"({"op":"open","request_id":)" + std::to_string(request) + R"(,"request":{"ids":[)" + ids +
         R"(],"max_tokens":60,"spec":0,"stop_ids":[)" + std::to_string(ProbeGate::kStopToken) +
         R"(],"cache_control":"bypass"}})";
}

class Replay {
 public:
  Replay(std::string plain, std::string resident) : plain_(std::move(plain)), resident_(std::move(resident)) {}

  void Begin() {
    link_.reset();
    slots_.clear();
  }

  void Step(const std::string& action, const Fields& pick, const Fields& want) {
    const auto number = [&](const char* name) { return std::stoi(pick.at(name)); };
    const std::string& at = want.at("at");
    int opened = 0;
    if (action == "loadPlugin") {
      const bool resident = pick.at("resident") == "1";
      link_ = std::make_unique<Link>(resident ? resident_ : plain_, resident);
    } else if (action == "startOk") {
      Move(at);
    } else if (action == "startFails") {
      link_->mode = pick.at("refused") == "1" ? "refuse" : "fail";
      Move(at);
    } else if (action == "openRequest") {
      opened = number("r");
      Command(OpenLine(opened), at);
    } else if (action == "startPrefill") {
      std::string line = R"({"op":"prefill","request_id":)" + std::to_string(number("r"));
      if (!pick.at("decs").empty()) line += R"(,"request_ids":[)" + pick.at("decs") + R"(],"every":1)";
      Command(line + "}", at);
    } else if (action == "stepRequests") {
      SetEnds(pick.at("ends"));
      Command(R"({"op":"step","request_ids":[)" + pick.at("ids") + "]}", at);
    } else if (action == "closeRequest") {
      Command(R"({"op":"close","request_id":)" + std::to_string(number("r")) + "}", at);
    } else if (action == "runBetween") {
      SetEnds(pick.at("ends"));
      Move(at);
    } else if (action == "runLayer" || action == "returnPass") {
      SetEnds("");
      Move(at);
    } else if (action == "passThrows") {
      link_->gate.throw_here = true;
      Move(at);
    } else if (action == "takeStop") {
      link_->Send({true, {}});
      Move(at);
    } else if (action == "leavePlugin") {
      Move(at);
    } else if (action == "startJoins" || action == "shutdownJoins" || action == "readerJoins") {
      link_->JoinThread();
    } else if (action == "closePixels" || action == "workerDropsJobs") {
      link_->gate.pixels = false;
    } else if (action != "sendCommand" && action != "clientLeaves" && action != "closeJobs" &&
               action != "shutdownSends" && action != "shutdownTimesOut" && action != "readerTimesOut" &&
               action != "exitProcess" && action != "afterExit") {
      Fail("the driver has no action " + action);
    }
    if (link_) Compare(want, opened);
  }

  void End() {
    if (link_) link_->Finish();
    link_.reset();
  }

 private:
  void Move(const std::string& at) {
    link_->Go();
    if (at != "ended") link_->Await(at);
  }
  void Command(const std::string& line, const std::string& at) {
    link_->Send({false, line});
    Move(at);
  }
  void SetEnds(const std::string& ids) {
    const auto list = Numbers(ids);
    link_->gate.ends = {list.begin(), list.end()};
  }

  void Compare(const Fields& want, int opened) {
    Link& link = *link_;
    const std::string& at = want.at("at");
    link.CheckFaults();
    Same(link.unjoined, std::stoi(want.at("unjoined")), "threads that are not joined");
    if (at == "ended") return;  // the thread runs to its end and touches its own stack only
    Same(link.done, want.at("done") == "1", "the done event");
    Same(link.poisoned, want.at("poisoned") == "1", "the poisoned state");
    Same(link.gate.finishes, std::stoi(want.at("finishes")), "the flushes at the stop");
    Same(link.gate.pixel_misses > 0, want.at("pixel") == "1", "a read of a removed pixel file");
    if (at == "guard" || at == "tls") Same(link.mapped_after_close, want.at("mapped") == "1", "the mapped library");
    if (!link.gate.active) return;
    std::vector<int> order, pages;
    std::map<int, int> slots;
    for (const auto& [slot, count] : link.gate.active()) {
      const int request = slots_.contains(slot) ? slots_.at(slot) : opened;
      Expect(request != 0, "a slot is active that no request opened");
      slots[slot] = request;
      order.push_back(request);
      pages.push_back(count);
    }
    slots_ = slots;
    Same(Join(order), want.at("order"), "the active requests, the oldest first");
    Same(Join(pages), want.at("pages"), "the pages of the active requests");
    for (const int request : Numbers(want.at("decode")))
      Expect(link.tokens[request] > 0, "a decoding request has no token line");
    for (const int request : Numbers(want.at("prompt")))
      Expect(link.tokens[request] == 0, "a waiting prompt has a token line");
    std::vector<int> paused;
    for (const auto& [request, count] : link.paused) {
      Same(count, 1, "the pause lines of a request");
      paused.push_back(request);
    }
    Same(Join(paused), want.at("paused"), "the requests with a pause line");
  }

  std::string plain_, resident_;
  std::unique_ptr<Link> link_;
  std::map<int, int> slots_;
};

Fields ReadFields(const std::string& text) {
  Fields out;
  std::istringstream in(text);
  for (std::string word; in >> word;) {
    const auto split = word.find('=');
    out[word.substr(0, split)] = word.substr(split + 1);
  }
  return out;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s PLAIN.so RESIDENT.so < traces\n", argv[0]);
    return 2;
  }
  Replay replay(argv[1], argv[2]);
  int traces = 0, steps = 0;
  std::map<std::string, int> actions;
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream in(line);
    std::string kind;
    in >> kind;
    if (kind == "TRACE") {
      in >> context;
      context = "trace " + context;
      replay.Begin();
      ++traces;
    } else if (kind == "STEP") {
      std::string number, action, rest;
      in >> number >> action;
      std::getline(in, rest);
      const auto bar = rest.find('|');
      const std::string trace = context.substr(0, context.find(','));
      context = trace + ", step " + number + " (" + action + ")";
      replay.Step(action, ReadFields(rest.substr(0, bar)), ReadFields(rest.substr(bar + 1)));
      ++actions[action];
      ++steps;
    } else if (kind == "END") {
      replay.End();
    }
  }
  std::printf("%d traces, %d steps: the code and the model agree\n", traces, steps);
  for (const auto& [action, count] : actions) std::printf("  %-18s %d\n", action.c_str(), count);
  return traces ? 0 : 1;
}
