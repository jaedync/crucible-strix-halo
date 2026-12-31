// Real threads that run one step at a time, in the order of a trace.
// Mutex and Condition take the place of std::mutex and std::condition_variable in the header under test (see the #define
// lines in each replay). A thread under control stops before each lock and in each wait, and the replay lets one go.
// The replay and its threads pass the turn with relaxed atomics and a raw futex, which ThreadSanitizer does not count as
// synchronization. So it sees only the mutex of the code, and reports each access that the mutex does not cover.
#pragma once
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <mutex>
#include <string>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "wire.h"

#if defined(__SANITIZE_THREAD__)
extern "C" void AnnotateIgnoreReadsBegin(const char* file, int line);
extern "C" void AnnotateIgnoreReadsEnd(const char* file, int line);
#endif

namespace steps {

// While it lives, ThreadSanitizer leaves out the reads of this thread. The replay reads the state of the code only while each
// thread stands still, and it takes no lock for that: a lock of the replay could hide a missing lock of the code.
struct Look {
#if defined(__SANITIZE_THREAD__)
  Look() { AnnotateIgnoreReadsBegin(__FILE__, __LINE__); }
  ~Look() { AnnotateIgnoreReadsEnd(__FILE__, __LINE__); }
#else
  Look() {}
  ~Look() {}
#endif
  Look(const Look&) = delete;
  Look& operator=(const Look&) = delete;
};

// Idle: between two commands. Lock: before a lock. Unlocked: after an unlock (only with stop_after_unlock). Asleep and
// Awake: in a wait, before and after its notify. Gate: a stop that the replay put in a hook of the code.
enum Place { kIdle = 1, kLock, kUnlocked, kAsleep, kAwake, kNotified, kGate };

inline void Wait(std::atomic<int>& word, int value) {
  const struct timespec limit{60, 0};
  while (word.load(std::memory_order_relaxed) == value)
    if (::syscall(SYS_futex, &word, FUTEX_WAIT_PRIVATE, value, &limit, nullptr, 0) != 0 && errno == ETIMEDOUT)
      wire::Fail("a step does not end: the code waits for something that no thread gives");
}
inline void Post(std::atomic<int>& word, int value) {
  word.store(value, std::memory_order_relaxed);
  ::syscall(SYS_futex, &word, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

class Condition;
struct Thread {
  std::atomic<int> turn{1};  // 1: the thread runs; 0: it stopped at `place`
  std::atomic<int> place{0};
  std::atomic<bool> free{false};  // it runs without stops from here on
  std::atomic<bool> stop_after_unlock{false}, stop_after_notify{false};
  std::atomic<const Condition*> sleeps_on{nullptr};

  // On the thread itself.
  void Stop(Place at) {
    if (free.load(std::memory_order_relaxed)) return;
    place.store(at, std::memory_order_relaxed);
    Post(turn, 0);
    Wait(turn, 0);
  }
  // On the replay.
  void Arrive() { Wait(turn, 1); }
  void Go() {
    if (place.load(std::memory_order_relaxed) == kAsleep) wire::Fail("the model runs a thread that no notify woke");
    Post(turn, 1);
    Arrive();
  }
  void Release() {
    free.store(true, std::memory_order_relaxed);
    Post(turn, 1);
  }
  Place At() const { return Place(place.load(std::memory_order_relaxed)); }
};

inline thread_local Thread* self = nullptr;
inline constexpr size_t kMaxThreads = 8;
inline std::array<std::atomic<Thread*>, kMaxThreads> threads{};
inline std::atomic<size_t> thread_count{0};
// With a value, a thread of the code that has no control yet takes the next one at its first lock.
inline std::atomic<Thread*> recruits{nullptr};
inline std::atomic<int> recruited{0};

inline void Control(Thread& thread) {
  self = &thread;
  threads.at(thread_count.fetch_add(1, std::memory_order_relaxed)).store(&thread, std::memory_order_relaxed);
}
inline void Forget() {
  for (auto& thread : threads) thread.store(nullptr, std::memory_order_relaxed);
  thread_count.store(0, std::memory_order_relaxed);
  recruited.store(0, std::memory_order_relaxed);
}

class Mutex {
 public:
  void lock() {
    if (Thread* const first = recruits.load(std::memory_order_relaxed); first && !self)
      Control(first[recruited.fetch_add(1, std::memory_order_relaxed)]);
    if (self) self->Stop(kLock);
    real.lock();
  }
  void unlock() {
    real.unlock();
    if (self && self->stop_after_unlock.load(std::memory_order_relaxed)) self->Stop(kUnlocked);
  }

 private:
  friend class Condition;
  std::mutex real;
};

class Condition {
 public:
  template <class Predicate>
  void wait(std::unique_lock<Mutex>& lock, Predicate ready) {
    while (!ready()) {
      if (!self) wire::Fail("a wait outside of the control of the replay");
      self->sleeps_on.store(this, std::memory_order_relaxed);
      lock.mutex()->real.unlock();
      self->Stop(kAsleep);
      lock.mutex()->real.lock();
    }
  }
  void notify_all() noexcept { Wake(kMaxThreads); }
  void notify_one() noexcept { Wake(1); }

 private:
  void Wake(size_t count) noexcept {
    for (auto& entry : threads) {
      Thread* const thread = entry.load(std::memory_order_relaxed);
      if (!count || !thread || thread->sleeps_on.load(std::memory_order_relaxed) != this) continue;
      thread->sleeps_on.store(nullptr, std::memory_order_relaxed);
      thread->place.store(kAwake, std::memory_order_relaxed);
      --count;
    }
    if (self && self->stop_after_notify.load(std::memory_order_relaxed)) self->Stop(kNotified);
  }
};

}  // namespace steps

namespace std {
using CrucibleStepMutex = steps::Mutex;
using CrucibleStepCondition = steps::Condition;
}  // namespace std
