// The probe gate (probe_gate.h) for the Rust side of link_probe.rs, and a pthread_join that reports its call.
#include <dlfcn.h>
#include <pthread.h>

#include <chrono>

#include "probe_gate.h"

namespace {
struct JoinWatch {
  std::mutex mutex;
  std::condition_variable called;
  pthread_t thread{};
  bool marked = false, joining = false;
};
JoinWatch& Watch() {
  static JoinWatch& watch = *new JoinWatch;  // never destroyed: a thread can still wait at the exit
  return watch;
}
}  // namespace

extern "C" {
// The owner thread marks itself.
void join_mark_thread() {
  std::lock_guard lock(Watch().mutex);
  Watch().thread = pthread_self();
  Watch().marked = true;
}
// 1 when a thread has called pthread_join for the marked thread, 0 when none did in 30 s.
int join_await_call() {
  std::unique_lock lock(Watch().mutex);
  return Watch().called.wait_for(lock, std::chrono::seconds(30), [] { return Watch().joining; });
}
// The Rust standard library links to this one, which stands in front of the one of glibc.
int pthread_join(pthread_t thread, void** result) {
  using Join = int (*)(pthread_t, void**);
  static const auto next = reinterpret_cast<Join>(dlsym(RTLD_NEXT, "pthread_join"));
  {
    std::lock_guard lock(Watch().mutex);
    if (Watch().marked && pthread_equal(Watch().thread, thread)) Watch().joining = true;
  }
  Watch().called.notify_all();
  return next(thread, result);
}

ProbeGate* gate_new() { return new ProbeGate; }
// 1 when the owner thread stands at the point, 0 when it is elsewhere after 30 s.
int gate_await(ProbeGate* gate, const char* point) {
  std::unique_lock lock(gate->mutex);
  return gate->moved.wait_for(lock, std::chrono::seconds(30), [&] { return gate->at == point; });
}
void gate_go(ProbeGate* gate, int free_run, int throws) {
  std::lock_guard lock(gate->mutex);
  gate->free_run = free_run;
  gate->throw_here = throws;
  gate->at.clear();
  gate->moved.notify_all();
}
void gate_remove_pixels(ProbeGate* gate) {
  std::lock_guard lock(gate->mutex);
  gate->pixels = false;
}
int gate_live(ProbeGate* gate) {
  std::lock_guard lock(gate->mutex);
  return gate->live_engines + gate->live_sessions + gate->live_backends;
}
int gate_pixel_misses(ProbeGate* gate) {
  std::lock_guard lock(gate->mutex);
  return gate->pixel_misses;
}
int gate_finishes(ProbeGate* gate) {
  std::lock_guard lock(gate->mutex);
  return gate->finishes;
}
}
