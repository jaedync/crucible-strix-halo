// One loop on several threads for host work at startup: file hashes, header reads and folder scans.
#pragma once
#include <cstddef>
#include <exception>
#include <functional>
#include <thread>
#include <vector>

namespace crucible {
// Calls `run` on this thread and on up to `threads` - 1 more, and comes back when each call ended. `run` takes its work
// from a shared counter, so a thread that cannot start (a process limit) leaves its share to the others. It must not throw.
// Returns the number of calls; 0 threads call nothing.
template<class Run>
size_t RunOnThreads(size_t threads, const Run& run) {
  if (!threads) return 0;
  std::vector<std::jthread> pool;
  try {
    pool.reserve(threads - 1);
    while (pool.size() + 1 < threads) pool.emplace_back(std::cref(run));
  } catch (const std::exception&) {
    threads = pool.size() + 1;
  }
  run();
  return threads;
}
}  // namespace crucible
