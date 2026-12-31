// an incremental save (ConversationStateIO::Save with a base) gives the same bytes as a full save, and a
// restore of it writes the same device bytes. Fake device memory, as compact_snapshot_cache_test.
#ifndef CRUCIBLE_DEBUG_NONFINITE
#define CRUCIBLE_DEBUG_NONFINITE 2
#endif
#include "../engine/gfx1151/limits.h"
#include "../engine/model/flashnext/geometry.h"
#include "../engine/runtime/draft_policy.h"
#include "../engine/model/flashnext/fixed_state.h"
#include "../engine/runtime/retained_prefix.h"
#include "../engine/runtime/bounds.h"
#include "../engine/layers/cache_storage.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

// ASan-safe std::malloc-forwarding OOM injector (same pattern as snapshot_bytes_test.cpp).
thread_local long allocations_left = -1, allocations_failed = 0;
[[gnu::noinline]] void* operator new(size_t bytes) {
  if (allocations_left == 0) {
    ++allocations_failed;
    throw std::bad_alloc();
  }
  if (allocations_left > 0) --allocations_left;
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void* operator new(size_t bytes, const std::nothrow_t&) noexcept {
  if (allocations_left == 0) {
    ++allocations_failed;
    return nullptr;
  }
  if (allocations_left > 0) --allocations_left;
  return std::malloc(bytes ? bytes : 1);
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }
struct SpareAllocations {
  const long left = std::exchange(allocations_left, -1);
  ~SpareAllocations() { allocations_left = left; }
};
using namespace crucible;
using __half = uint16_t;
constexpr int kPend = 258;
constexpr size_t QsaPoolFloats(int n) { return size_t((n + 127) / 128) * 4096; }
struct DeviceSpan { const void* pointer; size_t bytes; };
constexpr int hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1;
std::mutex pinned_mutex;
std::map<uintptr_t, size_t> pinned;
bool fail_pinned_alloc = false;
int copies = 0;
size_t copied = 0;
bool IsPinned(const void* pointer, size_t count) {
  std::lock_guard lock(pinned_mutex);
  const auto address = uintptr_t(pointer);
  for (const auto& [base, bytes] : pinned)
    if (address >= base && address - base <= bytes && count <= bytes - (address - base)) return true;
  return false;
}
size_t PinnedBytesTotal() {
  std::lock_guard lock(pinned_mutex);
  size_t total = 0;
  for (const auto& [base, bytes] : pinned) total += bytes;
  return total;
}
template<class T> int hipHostMalloc(T** output, size_t bytes) {
  const SpareAllocations spare;
  if (fail_pinned_alloc) return 1;
  *output = static_cast<T*>(std::malloc(bytes));
  if (!*output) return 1;
  std::lock_guard lock(pinned_mutex);
  pinned[uintptr_t(*output)] = bytes;
  return 0;
}
int hipHostFree(void* pointer) {
  {
    std::lock_guard lock(pinned_mutex);
    assert(pinned.erase(uintptr_t(pointer)) == 1);
  }
  std::free(pointer);
  return 0;
}
int hipMemcpy(void* output, const void* input, size_t bytes, int direction) {
  assert(IsPinned(direction == hipMemcpyDeviceToHost ? output : input, bytes));
  std::memcpy(output, input, bytes);
  ++copies;
  if (direction == hipMemcpyDeviceToHost) copied += bytes;
  return 0;
}
int hipStreamSynchronize(int stream) { assert(stream == 0); return 0; }
// Slot checkpoint buffers (slot_checkpoint_io.h): fake device memory.
constexpr int hipMemcpyDeviceToDevice = 2;
int live_device_allocs = 0;
bool fail_memset = false;
int hipMalloc(uint8_t** output, size_t bytes) {
  *output = static_cast<uint8_t*>(std::malloc(bytes));
  if (!*output) return 1;
  ++live_device_allocs;
  return 0;
}
int hipFree(void* pointer) {
  if (pointer) --live_device_allocs;
  std::free(pointer);
  return 0;
}
int hipMemset(void* pointer, int value, size_t bytes) {
  if (fail_memset) throw std::runtime_error("injected checkpoint memset failure");
  std::memset(pointer, value, bytes);
  return 0;
}
int fail_after = -1;
int hipMemcpyAsync(void* output, const void* input, size_t bytes, int direction, int stream) {
  if (fail_after >= 0 && fail_after-- == 0) throw std::runtime_error("injected checkpoint transfer failure");
  assert(direction == hipMemcpyDeviceToDevice && stream == 0);
  std::memcpy(output, input, bytes);
  return 0;
}
#define HIP_OK(expression) assert((expression) == 0)
#define HIP_OK_CLEANUP(x) HIP_OK(x)  // the destructor form (engine/gfx1151/common.h)
struct QsaCache { __half* k; __half* v; float* ik_raw; float* ik_pool; int raw_slots = 0; bool pool_bf16 = false; };
struct Layer {
  std::vector<__half> k, v;
  std::vector<float> raw, pool;
  QsaCache Allocate(int capacity, bool compact, bool pool_bf16 = false) {
    k.resize(size_t(capacity) * 512); v.resize(k.size());
    raw.resize(size_t(compact ? kQsaRawSlots : capacity) * 128);
    pool.resize(QsaPoolFloats(capacity));
    return {k.data(), v.data(), raw.data(), pool.data(), compact ? kQsaRawSlots : 0, pool_bf16};
  }
};
struct SequenceState {
  const int capacity;
  const int mtp_capacity = capacity;
  const bool compact_state;
  bool qsa_pool_bf16 = false;
  std::vector<int> hist;
  RetainedPrefix retained;
  std::map<int, float*> gstate, ghist, gpend;
  bool gdn_lazy = false;  // as engine/runtime/sequence_state.h
  std::map<int, QsaCache> qc;
  std::vector<DeviceSpan> FixedSpans() const {
    std::vector<DeviceSpan> spans;
    crucible::VisitFixedState(*this, sizeof(float) * 48 * kMaxRows * kPend,
                              [&](const void* pointer, size_t bytes) { spans.push_back({pointer, bytes}); });
    return spans;
  }
  std::vector<float> ple = std::vector<float>(16 * kWide);
  float* ple_ring = ple.data();
  // One GDN layer (state, history, pending rows): the fixed spans that a checkpoint buffer holds besides the PLE ring.
  std::vector<float> gdn_state = std::vector<float>(kGdnStateBytes / sizeof(float));
  std::vector<float> gdn_hist = std::vector<float>(kGdnHistBytes / sizeof(float));
  std::vector<float> gdn_pend = std::vector<float>(size_t(48) * kMaxRows * kPend);
  std::map<int, Layer> layers;
  int reset_count = 0;
  SequenceState(int cap, bool compact, bool mtp) : capacity(cap), compact_state(compact) {
    for (int l : {3, 7}) qc[l] = layers[l].Allocate(cap, compact);
    if (mtp) qc[kLayers] = layers[kLayers].Allocate(cap, compact);
    gstate[0] = gdn_state.data();
    ghist[0] = gdn_hist.data();
    gpend[0] = gdn_pend.data();
  }
  // As the engine's Reset: the GDN state and history and the PLE ring go to zero; the pending rows stay.
  void Reset() {
    ++reset_count;
    hist.clear();
    retained.Reset();
    std::fill(ple.begin(), ple.end(), 0);
    std::fill(gdn_state.begin(), gdn_state.end(), 0);
    std::fill(gdn_hist.begin(), gdn_hist.end(), 0);
  }
};
struct Engine {
  std::vector<std::unique_ptr<SequenceState>> sequences_;
  std::vector<float> logits = std::vector<float>(kVocab);
  float* logits_ = logits.data();
  OverlapLogitsState overlap_logits_;
  struct { bool active = false; } head_screen_ws_;
  const void* head_screen_plan_ = nullptr;
  bool fail_mtp = false;
  void EnsureMtpCache(SequenceState& state, int) {
    if (fail_mtp) throw std::runtime_error("injected MTP allocation failure");
    Layer tmp;
    QsaCache desc = tmp.Allocate(state.capacity, state.compact_state);
    auto [it, inserted] = state.layers.try_emplace(kLayers);
    try {
      auto [qit, qinserted] = state.qc.try_emplace(kLayers);
      (void)qinserted;
      it->second = std::move(tmp);
      desc.k = it->second.k.data();
      desc.v = it->second.v.data();
      desc.ik_raw = it->second.raw.data();
      desc.ik_pool = it->second.pool.data();
      qit->second = desc;
    } catch (...) {
      if (inserted) state.layers.erase(it);
      throw;
    }
  }
};
#include "../engine/runtime/conversation_snapshot.h"
#include "../engine/serve/batch_conversation_cache.h"
#include "../engine/serve/slot_base.h"
#include "../engine/runtime/slot_checkpoint_io.h"

// Writes rows [from, to) of every QSA layer, the pool blocks that hold them, the compact rings and the fixed state,
// as a forward of those rows does.
void Forward(SequenceState& s, size_t from, size_t to, uint32_t salt) {
  for (auto& [l, layer] : s.layers) {
    for (size_t row = from; row < to; ++row)
      for (size_t i = 0; i < 512; ++i) {
        layer.k[row * 512 + i] = __half(row * 31 + i + salt + l);
        layer.v[row * 512 + i] = __half(row * 17 + i + salt + l);
      }
    if (s.compact_state) {
      for (size_t i = 0; i < layer.raw.size(); ++i) layer.raw[i] = float(salt + i % 97 + to);
    } else {
      for (size_t row = from; row < to; ++row)
        for (size_t i = 0; i < 128; ++i) layer.raw[row * 128 + i] = float(row + i + salt);
    }
    if (to > from)
      for (size_t block = from / 128; block <= (to - 1) / 128; ++block)
        for (size_t i = 0; i < 4096; ++i) layer.pool[block * 4096 + i] = float(block * 7 + i + salt + to);
  }
  std::fill(s.ple.begin(), s.ple.end(), float(salt + to));
  for (auto* gdn : {&s.gdn_state, &s.gdn_hist, &s.gdn_pend})
    for (size_t i = 0; i < gdn->size(); ++i) (*gdn)[i] = float(salt + to + i % 89);
  s.hist.resize(to, int(salt % 1000));
  assert(s.retained.Forward(int(to - from), 0, int(to - from)).empty());
}
ConversationResume Resume(size_t length, bool mtp, int replay = 0) {
  ConversationResume r;
  r.length = length;
  r.mpos = mtp ? int(length) : 0;
  r.replay = replay;
  r.next_id = 3;
  r.logits.resize(kVocab, 1);
  return r;
}
std::vector<__half> Device(const SequenceState& s) {
  std::vector<__half> out;
  for (const auto& [l, layer] : s.layers) {
    out.insert(out.end(), layer.k.begin(), layer.k.end());
    out.insert(out.end(), layer.v.begin(), layer.v.end());
  }
  return out;
}

void SameAsFullSave(bool compact, bool mtp, int replay) {
  constexpr int kRows = 24576;  // 24 MB of K per layer: three whole chunks can be shared
  Engine e;
  e.sequences_.push_back(std::make_unique<SequenceState>(kRows, compact, mtp));
  e.sequences_.push_back(std::make_unique<SequenceState>(kRows, compact, mtp));
  SequenceState& s = *e.sequences_[0];
  std::vector<float> stk((kMaxRows + 1) * kWide, 5), carry(kWide, 6);
  const size_t n1 = 12000, n2 = 20000;
  Forward(s, 0, n1, 1);
  auto base = ConversationStateIO::Save(e, s, Resume(n1, mtp, replay), stk.data(), carry.data());
  // The slot replays its pending rows and decodes on: rows from n1 - replay change, nothing below.
  Forward(s, n1 - size_t(replay), n2, 2);
  std::fill(stk.begin(), stk.end(), 7.0f);
  const auto r2 = Resume(n2, mtp);
  const size_t full_copied = (copied = 0, ConversationStateIO::Save(e, s, r2, stk.data(), carry.data()), copied);
  const auto full = ConversationStateIO::Save(e, s, r2, stk.data(), carry.data());
  copied = 0;
  SaveBase from{base, n1 - size_t(replay)};
  assert(!ConversationStateIO::SharedSpans(s, n2, from).empty());
  const auto incremental = ConversationStateIO::Save(e, s, r2, stk.data(), carry.data(), from);
  // Bit for bit the same bytes, with fewer bytes copied from the device.
  assert(incremental->bytes == full->bytes && incremental->bytes.size() == full->bytes.size());
  const size_t shared = ConversationStateIO::SharedBytes(s, n2, from);
  assert(shared > 0 && copied + shared == full_copied && incremental->bytes.HeldElsewhere() == shared);
  std::vector<const void*> expected, kept;
  for (const auto& span : ConversationStateIO::SharedSpans(s, n2, from)) {
    const auto owners = base->bytes.ShareableOwners(span.base_offset, span.bytes);
    expected.insert(expected.end(), owners.begin(), owners.end());
  }
  assert(ConversationStateIO::SharedBytes(s, n2, from, &kept) == shared);
  assert(kept == expected && !kept.empty());
  // A restore of it writes the device bytes of the slot, also after the base is gone.
  const auto want = Device(s);
  SequenceState& other = *e.sequences_[1];
  Forward(other, 0, 100, 9);
  std::vector<float> stk2(stk.size(), 0), carry2(kWide, 0);
  from = {};
  base.reset();
  assert(incremental->bytes.HeldElsewhere() == 0);
  ConversationStateIO::Restore(e, other, *incremental, stk2.data(), carry2.data());
  assert(Device(other) == want && other.ple == s.ple && stk2 == stk && other.hist == s.hist);
  for (const auto& [l, layer] : s.layers) assert(other.layers.at(l).raw == layer.raw && other.layers.at(l).pool == layer.pool);
}

void RulesThatLimitSharing() {
  Engine e;
  e.sequences_.push_back(std::make_unique<SequenceState>(24576, false, true));
  SequenceState& s = *e.sequences_[0];
  std::vector<float> stk((kMaxRows + 1) * kWide, 5), carry(kWide, 6);
  Forward(s, 0, 12000, 1);
  const auto base = ConversationStateIO::Save(e, s, Resume(12000, true), stk.data(), carry.data());
  Forward(s, 12000, 16000, 2);
  const auto r = Resume(16000, true);
  // Rows round down to a pool block; fewer than 128 rows share nothing.
  assert(ConversationStateIO::SharedSpans(s, 16000, {base, 127}).empty());
  const auto spans = ConversationStateIO::SharedSpans(s, 16000, {base, 12000});
  assert(spans.size() == 2 * 4 && spans[0].bytes == 11904 * 1024);  // 93 blocks of 128 rows; K, V, raw and pool
  // A base of another trunk layout shares nothing (here: a compact ring against raw rows).
  e.sequences_.push_back(std::make_unique<SequenceState>(24576, true, true));
  SequenceState& compact = *e.sequences_[1];
  Forward(compact, 0, 12000, 1);
  const auto compact_base = ConversationStateIO::Save(e, compact, Resume(12000, true), stk.data(), carry.data());
  assert(ConversationStateIO::SharedSpans(s, 16000, {compact_base, 12000}).empty());
  assert(ConversationStateIO::Save(e, s, r, stk.data(), carry.data(), {compact_base, 12000})->bytes.HeldElsewhere() == 0);
  // A base whose size does not match its layout shares nothing.
  auto damaged = std::make_shared<ConversationSnapshot>(*base);
  damaged->bytes.pop_back();
  assert(ConversationStateIO::SharedSpans(s, 16000, {damaged, 12000}).empty());
  // The rule the caller keeps: if the slot wrote a row below the shared rows after the base, the bytes differ. So the
  // base must hold the slot's rows (BatchPrefixCache tracks it).
  for (auto& [l, layer] : s.layers)
    for (size_t row = 0; row < 11904; row += 100) { layer.k[row * 512] ^= 1; layer.v[row * 512] ^= 1; }
  const auto full = ConversationStateIO::Save(e, s, r, stk.data(), carry.data());
  const auto wrong = ConversationStateIO::Save(e, s, r, stk.data(), carry.data(), {base, 12000});
  assert(wrong->bytes.HeldElsewhere() > 0);
  assert(!(wrong->bytes == full->bytes));
}

// the pending replay rows of the new save were written after the base was held, so they never share.
void PendingRowsNeverShare() {
  Engine e;
  e.sequences_.push_back(std::make_unique<SequenceState>(24576, false, false));
  SequenceState& s = *e.sequences_[0];
  std::vector<float> stk((kMaxRows + 1) * kWide, 5), carry(kWide, 6);
  Forward(s, 0, 20000, 1);
  const auto base = ConversationStateIO::Save(e, s, Resume(20000, false), stk.data(), carry.data());
  Forward(s, 20000, 24000, 2);
  const auto r = Resume(24000, false, 8000);
  assert(ConversationStateIO::Settled(r) == 16000);
  const SaveBase from{base, 20000};
  const size_t settled = ConversationStateIO::SharedBytes(s, 16000, from), all = ConversationStateIO::SharedBytes(s, 24000, from);
  assert(settled > 0 && settled < all);  // 1 against 2 whole K chunks per layer
  const auto saved = ConversationStateIO::Save(e, s, r, stk.data(), carry.data(), from);
  assert(saved->bytes.HeldElsewhere() == settled);
  assert(saved->bytes == ConversationStateIO::Save(e, s, r, stk.data(), carry.data())->bytes);
}

// the slot base lifecycle of BatchPrefixCache (slot_base.h) with real snapshots.
void SlotBaseLifecycle() {
  Engine e;
  e.sequences_.push_back(std::make_unique<SequenceState>(24576, false, false));
  SequenceState& s = *e.sequences_[0];
  std::vector<float> stk((kMaxRows + 1) * kWide, 5), carry(kWide, 6);
  Forward(s, 0, 12000, 1);
  auto snapshot = ConversationStateIO::Save(e, s, Resume(12000, false, 37), stk.data(), carry.data());
  SlotBases<ConversationSnapshot, 4> bases;
  assert(!bases.Get(2).snapshot && bases.Get(2).rows == 0);
  // Hold: a restore or a save; the pending replay rows are not the slot's yet.
  bases.Hold(2, snapshot);
  assert(bases.Get(2).snapshot == snapshot && bases.Get(2).rows == 12000 - 37 && !bases.Get(1).snapshot);
  // A checkpoint resume keeps only the rows below its own pending rows; a longer checkpoint changes nothing.
  bases.Limit(2, 9000, 100);
  assert(bases.Get(2).rows == 8900);
  bases.Limit(2, 11000, 0);
  assert(bases.Get(2).rows == 8900);
  bases.Limit(2, 50, 100);
  assert(bases.Get(2).rows == 0 && ConversationStateIO::SharedSpans(s, 12000, {bases.Get(2).snapshot, 0}).empty());
  // The restore hook clears it.
  bases.Hold(2, snapshot);
  bases.Clear(2);
  assert(!bases.Get(2).snapshot);
  // Weak: an evicted snapshot that nothing else holds is gone, and the next save copies everything.
  bases.Hold(3, snapshot);
  snapshot.reset();
  assert(!bases.Get(3).snapshot);
}

// an eviction through Admit counts what the victim really frees (SnapshotBytes::OwnBytes), less the
// chunks that the save keeps, and the spill room uses that count.
void SpillRoomWithSharedChunks() {
  Engine e;
  e.sequences_.push_back(std::make_unique<SequenceState>(24576, false, false));
  SequenceState& s = *e.sequences_[0];
  std::vector<float> stk((kMaxRows + 1) * kWide, 5), carry(kWide, 6);
  Forward(s, 0, 20000, 1);
  const auto r1 = Resume(20000, false);
  const size_t bytes1 = ConversationStateIO::Bytes(e, s, r1, stk.data(), carry.data()) + kConversationPolicyBytes;
  const auto base = ConversationStateIO::Save(e, s, r1, stk.data(), carry.data());
  Forward(s, 20000, 24000, 2);
  const auto r2 = Resume(24000, false);
  const size_t bytes2 = ConversationStateIO::Bytes(e, s, r2, stk.data(), carry.data()) + kConversationPolicyBytes;
  const SaveBase from{base, 20000};
  const size_t shared = ConversationStateIO::SharedBytes(s, 24000, from);
  const SharedSave share{bytes2 - shared, ConversationStateIO::SharedOwners(s, 24000, from)};
  assert(shared > 0 && share.kept.size() * SnapshotChunkPool::kChunkBytes == shared);
  assert(base->bytes.OwnBytes() == base->bytes.size() && base->bytes.OwnBytes(share.kept) == base->bytes.size() - shared);
  const uint64_t reserve = 1 << 20;
  ConversationPolicy policy;
  policy.prefill_rows = 8;
  for (const bool shares : {true, false}) {
    BatchConversationCache<ConversationSnapshot> cache(bytes1 + bytes2 + 1000, {}, 1, reserve, false);
    std::vector<std::pair<uint64_t, size_t>> spilled;  // room, victim length
    cache.SetSpill([&](std::span<const int>, const ConversationPolicy&, const auto& entry, int, uint64_t room) {
      spilled.emplace_back(room, entry->snapshot->hist.size());
      return false;
    });
    // Session A's tail (the base), then session C, then session B's tail. One session is live (C), so A waits and
    // spills when B's save evicts it.
    const std::vector<int> b_key(24000, 5), c_key(100, 6);
    const auto other = [&](const std::vector<int>& key, const ConversationSnapshot& from) {
      auto copy = std::make_shared<ConversationSnapshot>(from);
      copy->hist = key;
      copy->resume.length = key.size();
      return std::shared_ptr<const ConversationSnapshot>(copy);
    };
    assert(cache.CaptureTail(base->hist, policy, bytes1, uint64_t(1) << 40, [&] { return base; }, true));
    assert(cache.CaptureTail(c_key, policy, 1000, uint64_t(1) << 40, [&] { return other(c_key, *base); }, true));
    // The host has room for B's new bytes only after A leaves.
    const uint64_t available = reserve + share.host_bytes - 1;
    const bool saved = cache.CaptureTail(b_key, policy, bytes2, available, [&] {
      return other(b_key, *ConversationStateIO::Save(e, s, r2, stk.data(), carry.data(), from));
    }, true, false, false, {}, shares ? share : SharedSave{});
    assert(saved && spilled.size() == 1 && spilled[0].second == 20000);
    // A frees its bytes less the chunks that B keeps (without sharing: all of A).
    const uint64_t freed = shares ? bytes1 - shared : bytes1;
    const uint64_t need = reserve + (shares ? share.host_bytes : bytes2);
    assert(spilled[0].first == (available + freed > need ? available + freed - need : 0));
  }
  // Admit refuses the save when A, less the chunks that the save keeps, frees too little; the same host need without
  // the kept chunks counts all of A and saves. Only C (live) and A are in the cache.
  for (const bool keeps : {true, false}) {
    BatchConversationCache<ConversationSnapshot> cache(bytes1 + bytes2 + 1000, {}, 1, reserve, false);
    const std::vector<int> b_key(24000, 5), c_key(100, 6);
    const auto other = [&](const std::vector<int>& key, const ConversationSnapshot& from) {
      auto copy = std::make_shared<ConversationSnapshot>(from);
      copy->hist = key;
      copy->resume.length = key.size();
      return std::shared_ptr<const ConversationSnapshot>(copy);
    };
    assert(cache.CaptureTail(base->hist, policy, bytes1, uint64_t(1) << 40, [&] { return base; }, true));
    assert(cache.CaptureTail(c_key, policy, 1000, uint64_t(1) << 40, [&] { return other(c_key, *base); }, true));
    // Short by one byte more than A frees with the kept chunks.
    const uint64_t available = reserve + share.host_bytes - (bytes1 - shared) - 1;
    const bool saved = cache.CaptureTail(b_key, policy, bytes2, available, [&] {
      return other(b_key, *ConversationStateIO::Save(e, s, r2, stk.data(), carry.data(), from));
    }, true, false, false, {}, keeps ? share : SharedSave{share.host_bytes, {}});
    // The refusal reads "protected": an empty cache would have room (the reason line counts whole entries).
    assert(saved == !keeps && (!keeps || cache.Status().last.refused == "protected"));
    assert(keeps ? cache.Bytes() == bytes1 + 1000 : cache.Bytes() == bytes2 + 1000);
  }
}

// the host copy of a Frontier point, made while the slot holds later rows, has the bytes of a save at the
// point.
ConversationResume FrontierResume(size_t length) {
  ConversationResume r;
  r.length = length;
  r.prompt_only = true;
  return r;
}
void SaveFromCheckpoint(bool compact, bool mtp, bool with_base, bool truncated) {
  Engine e;
  e.sequences_.push_back(std::make_unique<SequenceState>(24576, compact, mtp));
  SequenceState& s = *e.sequences_[0];
  std::vector<float> stk((kMaxRows + 1) * kWide, 0), carry(kWide, 0);  // the shared zero pair of target state
  const size_t f0 = 12032, f = 20096, n = 24000;  // grid points (multiples of 128); f0 holds one whole K chunk
  Forward(s, 0, f0, 1);
  const auto base = ConversationStateIO::Save(e, s, FrontierResume(f0), stk.data(), carry.data());
  Forward(s, f0, f, 2);
  const auto want = ConversationStateIO::Save(e, s, FrontierResume(f), stk.data(), carry.data());
  const size_t want_bytes = ConversationStateIO::Bytes(e, s, FrontierResume(f), stk.data(), carry.data());
  SlotCheckpointIO::Buffer buffer(SlotCheckpointIO::Bytes(s));
  SlotCheckpointIO::Save(s, buffer);
  const SlotCheckpoint point{s.hist, {}, 0, false, CheckpointKind::Frontier, 1, {f, false, false}};
  // The slot decodes on: the fixed state, the compact ring, the PLE ring and the pool blocks from f change.
  Forward(s, f, n, 3);
  if (truncated) s.hist.resize(n - 300);  // a tail save truncates the stream to its kept length
  const SaveBase from = with_base ? SaveBase{base, f0} : SaveBase{};
  copied = 0;
  const auto got = SlotCheckpointIO::SaveFrom(e, s, buffer, point, FrontierResume(f), stk.data(), carry.data(), from);
  assert(got->bytes == want->bytes && got->hist == want->hist && got->resume.length == f);
  assert(std::memcmp(&got->retained, &want->retained, sizeof(RetainedPrefix)) == 0);
  assert(got->bytes.HeldElsewhere() == (with_base ? ConversationStateIO::SharedBytes(s, f, from) : 0));
  assert(!with_base || got->bytes.HeldElsewhere() > 0);
  assert(ConversationStateIO::BytesAt(e, s, FrontierResume(f), f, stk.data(), carry.data()) == want_bytes);
  // A point whose rows the slot no longer holds, or a copy with MTP rows, is refused.
  SlotCheckpoint other = point;
  other.hist[5] += 1;
  bool threw = false;
  try { SlotCheckpointIO::SaveFrom(e, s, buffer, other, FrontierResume(f), stk.data(), carry.data()); }
  catch (const std::logic_error&) { threw = true; }
  assert(threw);
  auto with_mtp = FrontierResume(f);
  with_mtp.mpos = int(f);
  threw = false;
  try { SlotCheckpointIO::SaveFrom(e, s, buffer, point, with_mtp, stk.data(), carry.data()); }
  catch (const std::logic_error&) { threw = true; }
  assert(threw);
}

// fc-d2d: SlotCheckpointIO::CopyTo writes to the target slot the bytes
// that SaveFrom and then ConversationStateIO::Restore write, with no host stage (no pinned chunk, no host copy).
struct SlotBytes {
  std::map<int, Layer> layers;
  std::vector<float> ple, gdn_state, gdn_hist, gdn_pend;
  std::vector<int> hist;
  RetainedPrefix retained;
  bool mtp;
  explicit SlotBytes(const SequenceState& s)
      : layers(s.layers), ple(s.ple), gdn_state(s.gdn_state), gdn_hist(s.gdn_hist), gdn_pend(s.gdn_pend),
        hist(s.hist), retained(s.retained), mtp(s.qc.contains(kLayers)) {}
  // The fixed state only: GDN state, history and pending rows (review-fcd2d LOW-3).
  bool SameGdn(const SlotBytes& o) const {
    return gdn_state == o.gdn_state && gdn_hist == o.gdn_hist && gdn_pend == o.gdn_pend;
  }
  bool operator==(const SlotBytes& o) const {
    if (!SameGdn(o) || layers.size() != o.layers.size() || ple != o.ple || hist != o.hist || mtp != o.mtp ||
        std::memcmp(&retained, &o.retained, sizeof(RetainedPrefix)) != 0)
      return false;
    for (const auto& [l, layer] : layers) {
      const auto other = o.layers.find(l);
      if (other == o.layers.end() || layer.k != other->second.k || layer.v != other->second.v ||
          layer.raw != other->second.raw || layer.pool != other->second.pool)
        return false;
    }
    return true;
  }
};
void CopyToEqualsHostCopy(bool compact, bool donor_mtp, bool target_mtp, bool truncated) {
  constexpr int kRows = 24576;
  Engine e;
  e.sequences_.push_back(std::make_unique<SequenceState>(kRows, compact, donor_mtp));
  e.sequences_.push_back(std::make_unique<SequenceState>(kRows, compact, target_mtp));
  e.sequences_.push_back(std::make_unique<SequenceState>(kRows, compact, target_mtp));
  SequenceState& s = *e.sequences_[0];
  SequenceState& host = *e.sequences_[1];  // the host path: SaveFrom, then Restore
  SequenceState& copy = *e.sequences_[2];  // CopyTo
  std::vector<float> stk((kMaxRows + 1) * kWide, 0), carry(kWide, 0);  // the shared zero pair of target state
  const size_t f = 20096, n = 24000;
  Forward(s, 0, f, 1);
  SlotCheckpointIO::Buffer buffer(SlotCheckpointIO::Bytes(s));
  SlotCheckpointIO::Save(s, buffer);
  const SlotCheckpoint point{s.hist, {}, 0, false, CheckpointKind::Frontier, 1, {f, false, false}};
  // The donor decodes on: the fixed state, the compact ring, the PLE ring and the pool blocks from f change.
  Forward(s, f, n, 3);
  if (truncated) s.hist.resize(n - 300);
  // Both targets hold another session's rows in every span, also above f (a restore leaves those rows).
  Forward(host, 0, kRows, 7);
  Forward(copy, 0, kRows, 7);
  assert(SlotBytes(host) == SlotBytes(copy));
  const auto r = FrontierResume(f);
  const SlotBytes donor_before(s);
  ConversationStateIO::Restore(e, host, *SlotCheckpointIO::SaveFrom(e, s, buffer, point, r, stk.data(), carry.data()),
                               stk.data(), carry.data());
  const auto pinned_before = pinned;
  const int copies_before = copies;
  const auto stk_before = stk, carry_before = carry;
  SlotCheckpointIO::CopyTo(e, s, buffer, point, r, stk.data(), carry.data(), copy);
  assert(pinned == pinned_before && copies == copies_before);  // no host stage
  assert(SlotBytes(copy).SameGdn(SlotBytes(host)));  // the GDN spans come from the checkpoint buffer
  assert(SlotBytes(copy) == SlotBytes(host));
  assert(copy.hist == point.hist && copy.qc.contains(kLayers) == (donor_mtp || target_mtp));
  // The copy only reads the donor and its checkpoint buffer; the shared pair stays.
  assert(SlotBytes(s) == donor_before && stk == stk_before && carry == carry_before);
}
// Every refusal comes before the first write: the target keeps its bytes.
void CopyToRefuses() {
  constexpr int kRows = 24576;
  Engine e;
  e.sequences_.push_back(std::make_unique<SequenceState>(kRows, false, true));
  e.sequences_.push_back(std::make_unique<SequenceState>(kRows, false, true));
  e.sequences_.push_back(std::make_unique<SequenceState>(16384, false, true));
  e.sequences_.push_back(std::make_unique<SequenceState>(kRows, true, true));
  SequenceState& s = *e.sequences_[0];
  SequenceState& target = *e.sequences_[1];
  SequenceState& small = *e.sequences_[2];    // capacity below f
  SequenceState& compact = *e.sequences_[3];  // another trunk layout
  std::vector<float> stk((kMaxRows + 1) * kWide, 0), carry(kWide, 0);
  const size_t f = 20096;
  Forward(s, 0, f, 1);
  SlotCheckpointIO::Buffer buffer(SlotCheckpointIO::Bytes(s));
  SlotCheckpointIO::Save(s, buffer);
  const SlotCheckpoint point{s.hist, {}, 0, false, CheckpointKind::Frontier, 1, {f, false, false}};
  Forward(s, f, 24000, 3);
  Forward(target, 0, kRows, 7);
  Forward(small, 0, 16384, 7);
  Forward(compact, 0, kRows, 7);
  const auto refuses = [&](SequenceState& to, const SlotCheckpoint& at, const ConversationResume& r, auto error) {
    const SlotBytes before(to);
    bool threw = false;
    try { SlotCheckpointIO::CopyTo(e, s, buffer, at, r, stk.data(), carry.data(), to); }
    catch (const decltype(error)&) { threw = true; }
    assert(threw && SlotBytes(to) == before);
  };
  // Rows gone from the donor: another token below f, or a stream truncated below f.
  SlotCheckpoint other = point;
  other.hist[5] += 1;
  refuses(target, other, FrontierResume(f), std::logic_error(""));
  const auto hist = s.hist;
  s.hist.resize(f - 1);
  refuses(target, point, FrontierResume(f), std::logic_error(""));
  s.hist = hist;
  // A copy with MTP rows, another length, or the donor as its own target.
  auto with_mtp = FrontierResume(f);
  with_mtp.mpos = int(f);
  refuses(target, point, with_mtp, std::logic_error(""));
  refuses(target, point, FrontierResume(f - 128), std::logic_error(""));
  refuses(s, point, FrontierResume(f), std::logic_error(""));
  // A target with too few rows or another trunk layout.
  refuses(small, point, FrontierResume(f), std::runtime_error(""));
  refuses(compact, point, FrontierResume(f), std::runtime_error(""));
  // The good copy still runs after the refusals.
  SlotCheckpointIO::CopyTo(e, s, buffer, point, FrontierResume(f), stk.data(), carry.data(), target);
  assert(target.hist == point.hist);
}

// Header point: CopyPointTo gives another slot the bytes that a restore of the same
// checkpoint writes into the donor's own slot, for every byte a resumed prefill reads: the rows below the point (K, V,
// raw rows, pool groups, the pool block that holds the point), the compact ring and the fixed state. The donor ran on
// past the point, so its own rows above it, its ring and the pool block of the point differ from the checkpoint.
void CopyPointEqualsSlotRestore(bool compact, bool mtp, size_t f) {
  constexpr int kRows = 4096;
  Engine e;
  for (int i = 0; i < 3; ++i) e.sequences_.push_back(std::make_unique<SequenceState>(kRows, compact, i == 0 ? mtp : false));
  SequenceState& s = *e.sequences_[0];       // the donor
  SequenceState& ref = *e.sequences_[1];     // the donor's twin: an in-slot restore
  SequenceState& copy = *e.sequences_[2];    // CopyPointTo
  const size_t n = f + 700;
  for (SequenceState* who : {&s, &ref}) Forward(*who, 0, f, 1);
  SlotCheckpointIO::Buffer buffer(SlotCheckpointIO::Bytes(s));
  SlotCheckpointIO::Save(s, buffer);
  const SlotCheckpoint point{s.hist, {}, 0, false, CheckpointKind::Pre, 1, {}};
  for (SequenceState* who : {&s, &ref}) Forward(*who, f, n, 3);
  Forward(copy, 0, kRows, 7);  // another session's rows in every span
  const SlotBytes donor_before(s);
  SlotCheckpointIO::Restore(ref, buffer, point);
  const int pinned_before = copies;
  SlotCheckpointIO::CopyPointTo(s, buffer, point, copy);
  assert(copies == pinned_before && SlotBytes(s) == donor_before);  // no host stage; the donor is read only
  assert(copy.hist == point.hist && copy.gdn_lazy && SlotBytes(copy).SameGdn(SlotBytes(ref)) && copy.ple == ref.ple);
  for (const auto& [l, layer] : ref.layers) {
    if (l == kLayers) continue;
    const auto& other = copy.layers.at(l);
    assert(std::equal(layer.k.begin(), layer.k.begin() + std::ptrdiff_t(f * 512), other.k.begin()));
    assert(std::equal(layer.v.begin(), layer.v.begin() + std::ptrdiff_t(f * 512), other.v.begin()));
    const size_t raw = compact ? layer.raw.size() : f * 128;
    assert(std::equal(layer.raw.begin(), layer.raw.begin() + std::ptrdiff_t(raw), other.raw.begin()));
    const size_t pool = ((f + 127) / 128) * 4096;  // the groups below f and the block that holds it
    assert(std::equal(layer.pool.begin(), layer.pool.begin() + std::ptrdiff_t(pool), other.pool.begin()));
  }
  // The MTP layer is never copied (a speculative request warms it again).
  if (mtp) assert(!copy.qc.contains(kLayers));
}
void CopyPointRefuses() {
  constexpr int kRows = 4096;
  Engine e;
  e.sequences_.push_back(std::make_unique<SequenceState>(kRows, false, false));
  e.sequences_.push_back(std::make_unique<SequenceState>(kRows, false, false));
  e.sequences_.push_back(std::make_unique<SequenceState>(128, false, false));  // too few rows
  e.sequences_.push_back(std::make_unique<SequenceState>(kRows, true, false));  // another trunk layout
  SequenceState& s = *e.sequences_[0];
  SequenceState& target = *e.sequences_[1];
  SequenceState& small = *e.sequences_[2];
  SequenceState& compact = *e.sequences_[3];
  const size_t f = 236;
  Forward(s, 0, f, 1);
  SlotCheckpointIO::Buffer buffer(SlotCheckpointIO::Bytes(s));
  SlotCheckpointIO::Save(s, buffer);
  const SlotCheckpoint point{s.hist, {}, 0, false, CheckpointKind::Pre, 1, {}};
  Forward(s, f, 900, 3);
  Forward(target, 0, kRows, 7);
  Forward(small, 0, 128, 7);
  Forward(compact, 0, kRows, 7);
  const auto refuses = [&](SequenceState& donor, SequenceState& to, const SlotCheckpoint& at, auto error) {
    const SlotBytes before(to);
    bool threw = false;
    try { SlotCheckpointIO::CopyPointTo(donor, buffer, at, to); }
    catch (const decltype(error)&) { threw = true; }
    assert(threw && SlotBytes(to) == before);
  };
  refuses(s, s, point, std::logic_error(""));  // the donor as its own target
  SlotCheckpoint other = point;
  other.hist[5] += 1;
  refuses(s, target, other, std::logic_error(""));  // rows gone from the donor
  SlotCheckpoint longer = point;
  longer.hist.resize(f + 4);
  refuses(s, target, longer, std::logic_error(""));  // the buffer holds another position
  refuses(s, small, point, std::runtime_error(""));
  refuses(s, compact, point, std::runtime_error(""));
  // Regression H4/M3: CopyPointTo and Restore refuse pool_bf16 and buffer size mismatches cleanly.
  target.qsa_pool_bf16 = true;
  refuses(s, target, point, std::runtime_error(""));
  target.qsa_pool_bf16 = false;
  target.qc.begin()->second.pool_bf16 = true;
  refuses(s, target, point, std::runtime_error(""));
  target.qc.begin()->second.pool_bf16 = false;
  {
    const SlotBytes before(s);
    s.qsa_pool_bf16 = true;
    bool threw = false;
    try { SlotCheckpointIO::Restore(s, buffer, point); } catch (const std::runtime_error&) { threw = true; }
    assert(threw && SlotBytes(s) == before);
    s.qsa_pool_bf16 = false;
    const size_t real_saved = buffer.saved_bytes;
    buffer.saved_bytes = real_saved - 8;
    threw = false;
    try { SlotCheckpointIO::Restore(s, buffer, point); } catch (const std::runtime_error&) { threw = true; }
    assert(threw && SlotBytes(s) == before);
    buffer.saved_bytes = real_saved;
  }
  SlotCheckpointIO::CopyPointTo(s, buffer, point, target);  // the good copy still runs
  assert(target.hist == point.hist);
}

// An earlier change: a checkpoint buffer with a tail (fix A keeps the MTP carry after the spans) takes spans only
// up to the tail, and a save never writes the tail.
void SaveKeepsTheTail() {
  Engine e;
  e.sequences_.push_back(std::make_unique<SequenceState>(24576, true, false));
  SequenceState& s = *e.sequences_[0];
  Forward(s, 0, 20000, 1);
  const size_t spans = SlotCheckpointIO::Bytes(s), tail = kWide * sizeof(float);
  SlotCheckpointIO::Buffer buffer(spans + tail, tail);
  assert(buffer.bytes == spans + tail && buffer.tail == tail);
  std::memset(buffer.device + spans, 0x5A, tail);
  SlotCheckpointIO::Save(s, buffer);
  for (size_t i = 0; i < tail; ++i) assert(buffer.device[spans + i] == 0x5A);
  // Spans that reach into the tail are refused, also when the whole buffer would hold them.
  SlotCheckpointIO::Buffer small(spans + tail - 1, tail);
  bool threw = false;
  try { SlotCheckpointIO::Save(s, small); } catch (const std::logic_error&) { threw = true; }
  assert(threw);
  threw = false;
  try { SlotCheckpointIO::Buffer wrong(tail - 1, tail); } catch (const std::invalid_argument&) { threw = true; }
  assert(threw);
}

// The buffer can outlive a failed overwrite. Neither a copy nor a spill may use a partial image.
void CheckpointPublication() {
  Engine e;
  for (int i = 0; i < 2; ++i) e.sequences_.push_back(std::make_unique<SequenceState>(256, true, false));
  auto& donor = *e.sequences_[0];
  auto& target = *e.sequences_[1];
  constexpr size_t n = 128;
  Forward(donor, 0, n, 1);
  Forward(target, 0, n, 2);
  const SlotCheckpoint point{donor.hist, {}, 0, false, CheckpointKind::Frontier, 1, {n, false, false}};
  const auto resume = FrontierResume(n);
  std::vector<float> stk((kMaxRows + 1) * kWide), carry(kWide);
  SlotCheckpointIO::Buffer buf(SlotCheckpointIO::Bytes(donor));
  const SlotBytes before(target);
  auto refused = [&](auto operation) {
    bool threw = false;
    try { operation(); } catch (const std::exception&) { threw = true; }
    assert(threw && SlotBytes(target) == before);
  };
  auto check = [&] {
    refused([&] { SlotCheckpointIO::CopyPointTo(donor, buf, point, target); });
    refused([&] { SlotCheckpointIO::CopyTo(e, donor, buf, point, resume, stk.data(), carry.data(), target); });
    refused([&] { SlotCheckpointIO::SaveFrom(e, donor, buf, point, resume, stk.data(), carry.data()); });
    refused([&] { SlotCheckpointIO::SaveDerived(e, donor, buf, point, resume, stk.data(), carry.data(), {}); });
    refused([&] { SlotCheckpointIO::Restore(donor, buf, point); });
  };
  SlotCheckpointIO::Save(donor, buf);
  --buf.saved_bytes;
  check();
  SlotCheckpointIO::Save(donor, buf);
  buf.pool_bf16 = !buf.pool_bf16;
  check();
  SlotCheckpointIO::Save(donor, buf);
  buf.kv_layout = kQsaKvLayoutQ8;
  check();
  SlotCheckpointIO::Save(donor, buf);
  buf.kv_layout = kQsaKvLayoutQ8Q4_1;
  check();
  for (size_t i = 0; i < SlotCheckpointIO::Spans(donor, n).size(); ++i) {
    SlotCheckpointIO::Save(donor, buf);
    fail_after = int(i);
    bool failed = false;
    try { SlotCheckpointIO::Save(donor, buf); } catch (const std::runtime_error&) { failed = true; }
    assert(failed);
    check();
  }
  SlotCheckpointIO::Save(donor, buf);
  SlotCheckpointIO::CopyPointTo(donor, buf, point, target);
  assert(target.hist == point.hist && SlotBytes(target).SameGdn(SlotBytes(donor)));
}

// PR-T1a: Buffer constructor must free hipMalloc memory if hipMemset throws, and CopyPointTo/Restore
// must perform every host allocation before mutating target device state or history.
void TestSlotCheckpointBufferMemsetLeakAndCopyPointToOom() {
  const int before_allocs = live_device_allocs;
  fail_memset = true;
  bool threw_memset = false;
  try {
    SlotCheckpointIO::Buffer leaked(4096);
  } catch (const std::runtime_error&) {
    threw_memset = true;
  }
  fail_memset = false;
  assert(threw_memset && live_device_allocs == before_allocs);

  Engine e;
  e.sequences_.push_back(std::make_unique<SequenceState>(512, false, false));
  e.sequences_.push_back(std::make_unique<SequenceState>(512, false, false));
  auto& donor = *e.sequences_[0];
  auto& target = *e.sequences_[1];
  constexpr size_t kPoint = 236;
  Forward(donor, 0, kPoint, 1);
  SlotCheckpointIO::Buffer buf(SlotCheckpointIO::Bytes(donor));
  SlotCheckpointIO::Save(donor, buf);
  const SlotCheckpoint point{donor.hist, {}, 0, false, CheckpointKind::Pre, 1, {}};
  Forward(donor, kPoint, 400, 3);

  // Shorter target history forces target.hist = point.hist to allocate on copy.
  Forward(target, 0, 64, 7);
  target.hist.shrink_to_fit();
  const SlotBytes before_target(target);
  size_t copy_ooms = 0;
  for (long after = 0;; ++after) {
    bool ok = false;
    allocations_failed = 0;
    allocations_left = after;
    try {
      SlotCheckpointIO::CopyPointTo(donor, buf, point, target);
      ok = true;
    } catch (const std::bad_alloc&) {
      ++copy_ooms;
    }
    allocations_left = -1;
    if (!ok) {
      assert(SlotBytes(target) == before_target);
    } else {
      assert(target.hist == point.hist);
      break;
    }
  }
  assert(copy_ooms > 0);

  // Restore OOM sweep: every bad_alloc must leave donor unchanged; final unthrottled call succeeds.
  const SlotBytes before_donor(donor);
  size_t restore_ooms = 0;
  for (long after = 0;; ++after) {
    bool ok = false;
    allocations_failed = 0;
    allocations_left = after;
    try {
      SlotCheckpointIO::Restore(donor, buf, point);
      ok = true;
    } catch (const std::bad_alloc&) {
      ++restore_ooms;
    }
    allocations_left = -1;
    if (!ok) {
      assert(SlotBytes(donor) == before_donor);
    } else {
      assert(donor.hist == point.hist);
      break;
    }
  }
  assert(restore_ooms > 0);
  assert(SlotBytes(target).SameGdn(SlotBytes(donor)));
}

// Host-OOM safety for ConversationStateIO::Restore, RestorePaged, Save, and SavePaged:
// every host bad_alloc or pinned-allocation failure must fire before state.Reset(),
// hipMemcpy, EnsureMtpCache, or kv_pool mutations, leaving target state byte-identical.
void TestConversationSnapshotRestoreOom() {
  constexpr int kRows = 512;
  constexpr size_t kSnapLen = 192;
  for (const bool dst_has_mtp : {true, false}) {
    Engine e;
    e.sequences_.push_back(std::make_unique<SequenceState>(kRows, /*compact=*/true, /*mtp=*/true));
    e.sequences_.push_back(std::make_unique<SequenceState>(kRows, /*compact=*/true, dst_has_mtp));
    auto& src = *e.sequences_[0];
    auto& dst = *e.sequences_[1];
    Forward(src, 0, kSnapLen, 11);
    std::vector<float> src_stk((kMaxRows + 1) * kWide, 13.0f), src_carry(kWide, 17.0f);
    ConversationResume r = Resume(kSnapLen, /*mtp=*/true, /*replay=*/3);
    r.pending_tokens = {101, 102, 103, 104, 105, 106, 107, 108};
    r.have_carry = true;
    std::fill(r.logits.begin(), r.logits.end(), 2.5f);
    const auto snapshot = ConversationStateIO::Save(e, src, r, src_stk.data(), src_carry.data());

    // Keep dst.hist much smaller than snapshot->hist so dst.hist = snapshot.hist would allocate.
    Forward(dst, 0, 16, 29);
    dst.hist.shrink_to_fit();
    assert(dst.hist.capacity() < snapshot->hist.size());
    std::vector<float> dst_stk(src_stk.size(), -3.0f), dst_carry(src_carry.size(), -4.0f);
    std::fill(e.logits.begin(), e.logits.end(), -7.0f);
    e.overlap_logits_.Set(&dst, dst.hist.size());
    e.head_screen_ws_.active = true;
    e.head_screen_plan_ = &dst;

    const SlotBytes before_dst(dst);
    const auto before_stk = dst_stk, before_carry = dst_carry, before_logits = e.logits;
    const size_t pinned_before = pinned.size();

    // PinnedVector<float> hipHostMalloc failure must fire before Reset or hipMemcpy.
    {
      const int resets_before = dst.reset_count;
      const int copies_before = copies;
      fail_pinned_alloc = true;
      bool threw = false;
      try {
        (void)ConversationStateIO::Restore(e, dst, *snapshot, dst_stk.data(), dst_carry.data());
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      fail_pinned_alloc = false;
      assert(threw);
      assert(dst.reset_count == resets_before && copies == copies_before);
      assert(SlotBytes(dst) == before_dst && dst_stk == before_stk && dst_carry == before_carry);
      assert(e.logits == before_logits && e.overlap_logits_.sequence == &dst);
      assert(e.head_screen_ws_.active && e.head_screen_plan_ == &dst);
      assert(pinned.size() == pinned_before);
    }

    // Allocation-countdown sweep across every host operator new inside Restore.
    size_t restore_ooms = 0;
    for (long after = 0;; ++after) {
      const int resets_before = dst.reset_count;
      const int copies_before = copies;
      bool ok = false;
      ConversationResume got;
      allocations_failed = 0;
      allocations_left = after;
      try {
        got = ConversationStateIO::Restore(e, dst, *snapshot, dst_stk.data(), dst_carry.data());
        ok = true;
      } catch (const std::bad_alloc&) {
        ++restore_ooms;
      }
      allocations_left = -1;
      assert(pinned.size() == pinned_before);
      if (!ok) {
        assert(dst.reset_count == resets_before && copies == copies_before);
        assert(SlotBytes(dst) == before_dst && dst_stk == before_stk && dst_carry == before_carry);
        assert(e.logits == before_logits && e.overlap_logits_.sequence == &dst);
        assert(e.head_screen_ws_.active && e.head_screen_plan_ == &dst);
        assert(dst.qc.contains(kLayers) == dst_has_mtp);
      } else {
        assert(dst.reset_count == resets_before + 1 && copies > copies_before);
        assert(dst.hist == snapshot->hist && dst.qc.contains(kLayers));
        assert(dst_stk == src_stk && dst_carry == src_carry && e.logits == r.logits);
        assert(!e.overlap_logits_.sequence && !e.head_screen_ws_.active && !e.head_screen_plan_);
        assert(got.length == r.length && got.mpos == r.mpos && got.pending_tokens == r.pending_tokens);
        assert(got.logits == r.logits);
        break;
      }
    }
    assert(restore_ooms > 0);
  }

  // Save OOM sweep: read-only on state and zero pinned/host leaks on every bad_alloc.
  {
    Engine e;
    e.sequences_.push_back(std::make_unique<SequenceState>(kRows, /*compact=*/true, /*mtp=*/true));
    auto& src = *e.sequences_[0];
    Forward(src, 0, kSnapLen, 31);
    std::vector<float> stk((kMaxRows + 1) * kWide, 5.0f), carry(kWide, 6.0f);
    const auto r = Resume(kSnapLen, /*mtp=*/true, 0);
    const SlotBytes before_src(src);
    const size_t pinned_before = pinned.size();
    size_t save_ooms = 0;
    for (long after = 0;; ++after) {
      bool ok = false;
      std::shared_ptr<const ConversationSnapshot> snap;
      allocations_failed = 0;
      allocations_left = after;
      try {
        snap = ConversationStateIO::Save(e, src, r, stk.data(), carry.data());
        ok = true;
      } catch (const std::bad_alloc&) {
        ++save_ooms;
      }
      allocations_left = -1;
      assert(SlotBytes(src) == before_src);
      if (!ok) {
        assert(pinned.size() == pinned_before);
      } else {
        assert(snap && snap->hist == src.hist);
        snap.reset();
        assert(pinned.size() == pinned_before);
        break;
      }
    }
    assert(save_ooms > 0);
  }
}

void TestConversationSnapshotRestorePagedOom() {
  struct MockPagedKvPool {
    size_t payload_bytes = 0;
    std::vector<int32_t> pages;
    std::vector<std::vector<uint8_t>> storage;
    int restore_calls = 0;
    int sync_calls = 0;
    int promote_calls = 0;
    int canonicalize_calls = 0;
    int prepare_calls = 0;
    int checkpoint_calls = 0;
    size_t canonicalized_n = 0;
    size_t checkpoint_n = 0;
    const SequenceState* expect_state = nullptr;
    const Engine* expect_engine = nullptr;
    const std::vector<int>* expect_hist = nullptr;
    float expect_logit0 = 0.0f;

    std::vector<int32_t> SlotPages(int) const { return pages; }
    size_t PagePayloadBytes() const noexcept { return payload_bytes; }
    void ExtractPage(int32_t pid, uint8_t* dst) const {
      std::memcpy(dst, storage.at(size_t(pid)).data(), payload_bytes);
    }
    void RestorePage(int32_t pid, const uint8_t* src) {
      ++restore_calls;
      std::memcpy(storage.at(size_t(pid)).data(), src, payload_bytes);
    }
    void Synchronize() { ++sync_calls; }
    void PromotePdRestoredSlot(int) { ++promote_calls; }
    void CanonicalizeCompleted(int, size_t n) {
      ++canonicalize_calls;
      canonicalized_n = n;
    }
    void PrepareSlotForDecode(int) { ++prepare_calls; }
    void SaveRecurrentCheckpointAt(int, size_t n) {
      ++checkpoint_calls;
      checkpoint_n = n;
      if (expect_state && expect_hist) assert(expect_state->hist == *expect_hist);
      if (expect_engine) assert(expect_engine->logits[0] == expect_logit0);
    }
  };

  constexpr int kRows = 512;
  constexpr size_t kSnapLen = 192;  // 3 pages (multiple of 64: also exercises SaveRecurrentCheckpointAt)
  constexpr size_t kNumPages = 3;
  const auto layout = crucible::PagedQsaLayout::Make(/*trunk_layers=*/2, kQsaKvLayoutFp16, kQsaPoolBf16, kIdxDim);

  for (const bool dst_has_mtp : {true, false}) {
    Engine e;
    e.sequences_.push_back(std::make_unique<SequenceState>(kRows, /*compact=*/true, /*mtp=*/true));
    e.sequences_.push_back(std::make_unique<SequenceState>(kRows, /*compact=*/true, dst_has_mtp));
    auto& src = *e.sequences_[0];
    auto& dst = *e.sequences_[1];
    for (int l : {3, 7}) {
      src.qc[l].k = nullptr;
      src.qc[l].v = nullptr;
      src.qc[l].ik_pool = nullptr;
      dst.qc[l].k = nullptr;
      dst.qc[l].v = nullptr;
      dst.qc[l].ik_pool = nullptr;
    }
    Forward(src, 0, kSnapLen, 41);
    std::vector<float> src_stk((kMaxRows + 1) * kWide, 21.0f), src_carry(kWide, 23.0f);
    ConversationResume r = Resume(kSnapLen, /*mtp=*/true, /*replay=*/0);
    r.pending_tokens = {201, 202, 203, 204, 205, 206};
    r.have_carry = true;
    r.prompt_only = true;
    std::fill(r.logits.begin(), r.logits.end(), 3.25f);

    MockPagedKvPool src_pool;
    src_pool.payload_bytes = layout.page_payload_bytes;
    src_pool.pages = {0, 1, 2};
    src_pool.storage.assign(kNumPages, std::vector<uint8_t>(layout.page_payload_bytes, 0));
    for (size_t p = 0; p < kNumPages; ++p)
      for (size_t i = 0; i < layout.page_payload_bytes; ++i)
        src_pool.storage[p][i] = static_cast<uint8_t>((p * 53 + i * 7 + 19) & 0xFF);

    const auto snapshot = ConversationStateIO::SavePaged(e, src, src_pool, 0, r, src_stk.data(), src_carry.data());

    // SavePaged OOM sweep: read-only on state/pool and zero pinned leaks on bad_alloc.
    if (dst_has_mtp) {
      const SlotBytes before_src(src);
      const auto before_src_storage = src_pool.storage;
      const size_t pinned_before_save = pinned.size();
      size_t save_paged_ooms = 0;
      for (long after = 0;; ++after) {
        bool ok = false;
        std::shared_ptr<const ConversationSnapshot> again;
        allocations_failed = 0;
        allocations_left = after;
        try {
          again = ConversationStateIO::SavePaged(e, src, src_pool, 0, r, src_stk.data(), src_carry.data());
          ok = true;
        } catch (const std::bad_alloc&) {
          ++save_paged_ooms;
        }
        allocations_left = -1;
        assert(SlotBytes(src) == before_src && src_pool.storage == before_src_storage);
        if (!ok) {
          assert(pinned.size() == pinned_before_save);
        } else {
          assert(again && again->bytes == snapshot->bytes);
          again.reset();
          assert(pinned.size() == pinned_before_save);
          break;
        }
      }
      assert(save_paged_ooms > 0);
    }

    Forward(dst, 0, 16, 59);
    dst.hist.shrink_to_fit();
    assert(dst.hist.capacity() < snapshot->hist.size());
    std::vector<float> dst_stk(src_stk.size(), -5.0f), dst_carry(src_carry.size(), -6.0f);
    std::fill(e.logits.begin(), e.logits.end(), -9.0f);
    e.overlap_logits_.Set(&dst, dst.hist.size());
    e.head_screen_ws_.active = true;
    e.head_screen_plan_ = &dst;

    MockPagedKvPool dst_pool;
    dst_pool.payload_bytes = layout.page_payload_bytes;
    dst_pool.pages = {0, 1, 2};
    dst_pool.storage.assign(kNumPages, std::vector<uint8_t>(layout.page_payload_bytes, 0xA5));
    dst_pool.expect_state = &dst;
    dst_pool.expect_engine = &e;
    dst_pool.expect_hist = &snapshot->hist;
    dst_pool.expect_logit0 = 3.25f;

    const SlotBytes before_dst(dst);
    const auto before_stk = dst_stk, before_carry = dst_carry, before_logits = e.logits;
    const auto before_pool_storage = dst_pool.storage;
    const size_t pinned_before = pinned.size();

    const auto assert_untouched = [&](int resets_before, int copies_before) {
      assert(dst.reset_count == resets_before && copies == copies_before);
      assert(SlotBytes(dst) == before_dst && dst_stk == before_stk && dst_carry == before_carry);
      assert(e.logits == before_logits && e.overlap_logits_.sequence == &dst);
      assert(e.head_screen_ws_.active && e.head_screen_plan_ == &dst);
      assert(dst.qc.contains(kLayers) == dst_has_mtp);
      assert(dst_pool.restore_calls == 0 && dst_pool.sync_calls == 0 && dst_pool.promote_calls == 0);
      assert(dst_pool.canonicalize_calls == 0 && dst_pool.prepare_calls == 0 && dst_pool.checkpoint_calls == 0);
      assert(dst_pool.storage == before_pool_storage);
      assert(pinned.size() == pinned_before);
    };

    // Invalid page table, mismatched page payload, and truncated bytes must fail before EnsureMtpCache or Reset.
    {
      const int resets_before = dst.reset_count, copies_before = copies;
      dst_pool.pages = {0, 1};
      bool threw = false;
      try { (void)ConversationStateIO::RestorePaged(e, dst, dst_pool, 0, *snapshot, dst_stk.data(), dst_carry.data()); }
      catch (const std::runtime_error&) { threw = true; }
      dst_pool.pages = {0, 1, 2};
      assert(threw);
      assert_untouched(resets_before, copies_before);

      dst_pool.payload_bytes = layout.page_payload_bytes - 16;
      threw = false;
      try { (void)ConversationStateIO::RestorePaged(e, dst, dst_pool, 0, *snapshot, dst_stk.data(), dst_carry.data()); }
      catch (const std::runtime_error&) { threw = true; }
      dst_pool.payload_bytes = layout.page_payload_bytes;
      assert(threw);
      assert_untouched(resets_before, copies_before);

      auto truncated = *snapshot;
      truncated.bytes.pop_back();
      threw = false;
      try { (void)ConversationStateIO::RestorePaged(e, dst, dst_pool, 0, truncated, dst_stk.data(), dst_carry.data()); }
      catch (const std::runtime_error&) { threw = true; }
      assert(threw);
      // Drop temporary copy before checking pinned_before.
      truncated = {};
      assert_untouched(resets_before, copies_before);
    }

    // PinnedVector<float> hipHostMalloc failure must fire before Reset, hipMemcpy, or kv_pool writes.
    {
      const int resets_before = dst.reset_count, copies_before = copies;
      fail_pinned_alloc = true;
      bool threw = false;
      try { (void)ConversationStateIO::RestorePaged(e, dst, dst_pool, 0, *snapshot, dst_stk.data(), dst_carry.data()); }
      catch (const std::bad_alloc&) { threw = true; }
      fail_pinned_alloc = false;
      assert(threw);
      assert_untouched(resets_before, copies_before);
    }

    // Allocation-countdown sweep across every host operator new inside RestorePaged.
    size_t restore_paged_ooms = 0;
    for (long after = 0;; ++after) {
      const int resets_before = dst.reset_count, copies_before = copies;
      bool ok = false;
      ConversationResume got;
      allocations_failed = 0;
      allocations_left = after;
      try {
        got = ConversationStateIO::RestorePaged(e, dst, dst_pool, 0, *snapshot, dst_stk.data(), dst_carry.data());
        ok = true;
      } catch (const std::bad_alloc&) {
        ++restore_paged_ooms;
      }
      allocations_left = -1;
      if (!ok) {
        assert_untouched(resets_before, copies_before);
      } else {
        assert(pinned.size() == pinned_before);
        assert(dst.reset_count == resets_before + 1 && copies > copies_before);
        assert(dst.hist == snapshot->hist && dst.qc.contains(kLayers));
        assert(dst_stk == src_stk && dst_carry == src_carry && e.logits == r.logits);
        assert(!e.overlap_logits_.sequence && !e.head_screen_ws_.active && !e.head_screen_plan_);
        assert(dst_pool.restore_calls == int(kNumPages) && dst_pool.sync_calls == 1);
        assert(dst_pool.promote_calls == 1 && dst_pool.canonicalize_calls == 1 && dst_pool.canonicalized_n == kSnapLen);
        assert(dst_pool.prepare_calls == 1 && dst_pool.checkpoint_calls == 1 && dst_pool.checkpoint_n == kSnapLen);
        assert(dst_pool.storage == src_pool.storage);
        assert(got.length == r.length && got.mpos == r.mpos && got.pending_tokens == r.pending_tokens);
        assert(got.logits == r.logits);
        break;
      }
    }
    assert(restore_paged_ooms > 0);
  }
}

void CheckSharedPartAliases() {
  // Three addresses in one bucket, plus an alias and an unmatched source after substitution.
  std::array<uint8_t, 64> bytes{};
  const std::vector<ConversationStateIO::SharedSpan> shared = {
      {bytes.data(), 0, 4}, {bytes.data() + 7, 4, 4}, {bytes.data(), 8, 2}};
  const std::vector<DeviceSpan> spans = {{bytes.data() + 7, 4}, {bytes.data() + 14, 4}, {bytes.data(), 6}};
  const SnapshotBytes base;
  const auto parts = ConversationStateIO::SharedParts(spans, shared, base);
  assert(parts.size() == 4);
  assert(parts[0].from == &base && parts[0].from_offset == 4 && parts[0].bytes == 4);
  assert(!parts[1].from && parts[1].device == bytes.data() + 14 && parts[1].bytes == 4);
  assert(parts[2].from == &base && parts[2].from_offset == 0 && parts[2].bytes == 4);
  assert(!parts[3].from && parts[3].device == bytes.data() + 4 && parts[3].bytes == 2);
}

#ifndef TAIL_INCR_TEST_NO_MAIN
int main() {
  CheckSharedPartAliases();
  TestConversationSnapshotRestoreOom();
  TestConversationSnapshotRestorePagedOom();
  TestSlotCheckpointBufferMemsetLeakAndCopyPointToOom();
  CheckpointPublication();
  SaveKeepsTheTail();
  for (bool compact : {false, true})
    for (bool donor_mtp : {false, true})
      for (bool target_mtp : {false, true})
        for (bool truncated : {false, true}) CopyToEqualsHostCopy(compact, donor_mtp, target_mtp, truncated);
  CopyToRefuses();
  for (bool compact : {false, true})
    for (bool mtp : {false, true})
      for (size_t f : {232, 236, 1024, 1028, 2048 + 4}) CopyPointEqualsSlotRestore(compact, mtp, f);
  CopyPointRefuses();
  for (bool compact : {false, true})
    for (bool mtp : {false, true})
      for (bool with_base : {false, true})
        for (bool truncated : {false, true}) SaveFromCheckpoint(compact, mtp, with_base, truncated);
  for (bool compact : {false, true})
    for (bool mtp : {false, true})
      for (int replay : {0, 37}) SameAsFullSave(compact, mtp, replay);
  RulesThatLimitSharing();
  PendingRowsNeverShare();
  SlotBaseLifecycle();
  SpillRoomWithSharedChunks();
  std::puts("tail_incr_test passed (with the slot frontier copy)");
  return 0;
}
#endif
