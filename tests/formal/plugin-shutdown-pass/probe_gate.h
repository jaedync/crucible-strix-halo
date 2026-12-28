// The meeting point of the driver (conformance.cpp) and the probe plugin (probe_plugin.cc). The owner thread stops at
// named points, and the driver releases it one point at a time, so a trace of the model decides the order.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

struct ProbeGate {
  static constexpr int kStopToken = 9;

  std::mutex mutex;
  std::condition_variable moved;
  std::string at;         // where the owner thread stands; empty while it runs
  bool free_run = false;  // the end of a trace: no point stops the thread

  // The driver writes these while the owner thread stands at a point.
  std::set<int> ends;       // the requests whose next decode token is the stop ID
  bool throw_here = false;  // the pass throws at the point where it stands
  bool pixels = true;       // the pixel folder of the server exists

  // The engine writes these.
  int live_engines = 0, live_sessions = 0, live_backends = 0, finishes = 0, pixel_misses = 0;
  std::vector<std::string> faults;
  // The active requests in admission order, each with its number of pages. Set while a session exists.
  std::function<std::vector<std::pair<int, int>>()> active;

  void Stop(const std::string& point) {
    std::unique_lock lock(mutex);
    if (free_run) return;
    at = point;
    moved.notify_all();
    moved.wait(lock, [&] { return at.empty(); });
  }
  bool TakeThrow() { return std::exchange(throw_here, false); }
};
