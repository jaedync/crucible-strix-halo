#pragma once
// Shared CPU snapshot fixture with simulated device allocations and copy checks.
#include "../engine/gfx1151/limits.h"
#include "../engine/model/flashnext/geometry.h"
#include "../engine/runtime/draft_policy.h"
#include "../engine/model/flashnext/fixed_state.h"
#include "../engine/runtime/retained_prefix.h"
#include "../engine/runtime/bounds.h"
#include "../engine/layers/cache_storage.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <functional>
#include <cstdlib>
#include <cstdint>
#include <map>
#include <atomic>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <vector>
using namespace crucible;
using __half = uint16_t;
constexpr int kPend = 258;
constexpr size_t QsaPoolFloats(int n) { return size_t((n + 127) / 128) * 4096; }
struct DeviceSpan { const void* pointer; size_t bytes; };
constexpr int hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1;
std::map<uintptr_t, size_t> pinned;
std::mutex pinned_mutex;
std::atomic<bool> fail_pinned_allocation = false;
size_t PinnedCount() { std::lock_guard lock(pinned_mutex); return pinned.size(); }
int snapshot_fences = 0;
int hipStreamSynchronize(int stream) { assert(stream == 0); ++snapshot_fences; return 0; }
bool IsPinned(const void* p, size_t n) {
  std::lock_guard lock(pinned_mutex);
  const auto address = uintptr_t(p);
  for (const auto& [base, bytes] : pinned)
    if (address >= base && address - base <= bytes && n <= bytes - (address - base)) return true;
  return false;
}
// One-shot receipt barrier, installed only while a loopback sender is running.
std::atomic<std::function<void()>*> before_pin{nullptr};
template<class T> int hipHostMalloc(T** out, size_t n) {
  if (auto* hook = before_pin.exchange(nullptr)) (*hook)();
  if (fail_pinned_allocation) return 1;
  *out = static_cast<T*>(std::malloc(n));
  if (!*out) return 1;
  std::lock_guard lock(pinned_mutex);
  pinned[uintptr_t(*out)] = n;
  return 0;
}
int hipHostFree(void* p) {
  std::lock_guard lock(pinned_mutex);
  assert(pinned.erase(uintptr_t(p)) == 1);
  std::free(p);
  return 0;
}
inline int hipMemcpy(void* out, const void* in, size_t n, int direction) {
  assert(IsPinned(direction == hipMemcpyDeviceToHost ? out : in, n));
  std::memcpy(out, in, n); return 0;
}
#define HIP_OK(expr) assert((expr) == 0)
#define HIP_OK_CLEANUP(x) HIP_OK(x)  // the destructor form (engine/gfx1151/common.h)
struct QsaCache { __half* k; __half* v; float* ik_raw; float* ik_pool; int raw_slots = 0; bool pool_bf16 = false; int kv_layout = 0; };
struct SequenceState {
  const int capacity, mtp_capacity;
  bool compact_state = false;
  bool qsa_pool_bf16 = false;
  int qsa_kv_layout = 0;
  std::vector<int> hist;
  RetainedPrefix retained;
  std::map<int, float*> gstate, ghist, gpend;
  bool gdn_lazy = false;  // as engine/runtime/sequence_state.h
  std::map<int, QsaCache> qc;
  // As engine/runtime/sequence_state.h: the one list of the fixed-size buffers.
  std::vector<DeviceSpan> FixedSpans() const {
    std::vector<DeviceSpan> spans;
    crucible::VisitFixedState(*this, sizeof(float) * 48 * kMaxRows * kPend,
                              [&](const void* pointer, size_t bytes) { spans.push_back({pointer, bytes}); });
    return spans;
  }
  float* ple_ring;
  std::vector<float> g, h, p, ple, raw, pool, trunk_raw, trunk_pool;
  std::vector<__half> k, v, trunk_k, trunk_v;
  explicit SequenceState(int cap, int mtp_rows = 0) : capacity(cap), mtp_capacity(mtp_rows ? mtp_rows : cap), g(kGdnStateBytes / sizeof(float)), h(16 * 10240),
      p(48 * kMaxRows * kPend), ple(16 * kWide), raw(cap * 128), pool(QsaPoolFloats(cap)),
      trunk_raw(cap * 128), trunk_pool(QsaPoolFloats(cap)), k(cap * 512), v(cap * 512),
      trunk_k(cap * 512), trunk_v(cap * 512) {
    gstate[0] = g.data(); ghist[0] = h.data(); gpend[0] = p.data(); ple_ring = ple.data();
    qc[3] = {trunk_k.data(), trunk_v.data(), trunk_raw.data(), trunk_pool.data()};
    qc[kLayers] = {k.data(), v.data(), raw.data(), pool.data()};
  }
  void Reset() {
    hist.clear(); retained.Reset();
    std::fill(g.begin(), g.end(), 0); std::fill(h.begin(), h.end(), 0); std::fill(ple.begin(), ple.end(), 0);
  }
};
struct Engine {
  std::vector<std::unique_ptr<SequenceState>> sequences_;
  std::vector<float> logits = std::vector<float>(kVocab);
  float* logits_ = logits.data();
  OverlapLogitsState overlap_logits_;
  struct { bool active = false; } head_screen_ws_;
  const void* head_screen_plan_ = nullptr;
  bool mtp_fail = false;
  void EnsureMtpCache(SequenceState& state, int position) {
    if (mtp_fail || position != 0) throw std::runtime_error("MTP allocation failed");
    state.raw.resize(size_t(state.compact_state ? 16 : state.capacity) * 128);
    state.qc[kLayers] = {state.k.data(), state.v.data(), state.raw.data(), state.pool.data(),
                        state.compact_state ? 16 : 0};
  }
};
#include "../engine/runtime/conversation_snapshot.h"

template<class F> void Reject(F run) {
  bool rejected = false;
  try { run(); } catch (const std::runtime_error&) { rejected = true; }
  assert(rejected);
}
