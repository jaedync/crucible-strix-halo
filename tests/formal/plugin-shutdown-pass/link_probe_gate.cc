// The probe gate (probe_gate.h) for the Rust side of link_probe.rs.
#include <chrono>

#include "probe_gate.h"

extern "C" {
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
