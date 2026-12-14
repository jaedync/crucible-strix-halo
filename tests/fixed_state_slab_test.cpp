// CPU unit tests for contiguous 256-byte-aligned fixed sequence state slab planning, binding, and RAII teardown.
#include "../engine/model/flashnext/fixed_state.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace crucible;

namespace {

struct FakeSlabState {
  std::map<int, float*> gstate, ghist, gpend;
  float* ple_ring = nullptr;
};

template <class Ex, class Fn>
void ExpectThrows(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const Ex&) {
    threw = true;
  }
  assert(threw);
}

void CheckAlignedAndDisjoint(const FixedStateSlabPlan& plan, size_t pend_bytes) {
  struct Span {
    size_t begin;
    size_t end;
  };
  std::vector<Span> spans;
  spans.reserve(plan.layers.size() * 3 + 1);
  for (const auto& entry : plan.layers) {
    assert(entry.gstate % kFixedStateSlabAlign == 0);
    assert(entry.ghist % kFixedStateSlabAlign == 0);
    assert(entry.gpend % kFixedStateSlabAlign == 0);
    spans.push_back({entry.gstate, entry.gstate + kGdnStateBytes});
    spans.push_back({entry.ghist, entry.ghist + kGdnHistBytes});
    spans.push_back({entry.gpend, entry.gpend + pend_bytes});
  }
  assert(plan.ple_ring % kFixedStateSlabAlign == 0);
  spans.push_back({plan.ple_ring, plan.ple_ring + kPleRingBytes});
  assert(plan.total_bytes % kFixedStateSlabAlign == 0);

  std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.begin < b.begin; });
  for (size_t i = 0; i < spans.size(); ++i) {
    assert(spans[i].begin < spans[i].end);
    assert(spans[i].end <= plan.total_bytes);
    if (i > 0) assert(spans[i - 1].end <= spans[i].begin);
  }
}

void TestAlignmentHelper() {
  assert(kFixedStateSlabAlign == 256);
  assert(AlignFixedStateOffset(0) == 0);
  assert(AlignFixedStateOffset(1) == 256);
  assert(AlignFixedStateOffset(255) == 256);
  assert(AlignFixedStateOffset(256) == 256);
  assert(AlignFixedStateOffset(257) == 512);
  ExpectThrows<std::overflow_error>([] { (void)AlignFixedStateOffset(SIZE_MAX); });
  ExpectThrows<std::overflow_error>([] { (void)AlignFixedStateOffset(SIZE_MAX - 100); });
}

void TestTrunkLayoutAndRoundTrip() {
  constexpr int kPend = 258;
  constexpr size_t kPendBytes8 = sizeof(float) * kGdnHeads * 8 * kPend;
  constexpr size_t kPendBytes16 = sizeof(float) * kGdnHeads * 16 * kPend;
  const int expected_gdn_layers = kLayers - kLayers / kQsaPeriod;

  // Build unsorted trunk GDN layer list to verify deterministic ascending layout order.
  std::vector<int> layers;
  for (int l = kLayers - 1; l >= 0; --l) {
    if (!IsQsa(l)) layers.push_back(l);
  }
  assert(int(layers.size()) == expected_gdn_layers);

  const FixedStateSlabPlan plan = PlanFixedStateSlab(layers, kPendBytes8);
  assert(int(plan.layers.size()) == expected_gdn_layers);
  const size_t logical_bytes =
      size_t(expected_gdn_layers) * (kGdnStateBytes + kGdnHistBytes + kPendBytes8) + kPleRingBytes;
#ifdef QWEN4_MODEL_TARGET
  assert(logical_bytes == 87100928);
#else
  assert(logical_bytes == 151770112);
#endif
  // Every standard buffer size is a 256-byte multiple, so coalescing adds zero padding bytes.
  assert(plan.total_bytes == logical_bytes);
  CheckAlignedAndDisjoint(plan, kPendBytes8);

  // Verify 16-row pending span and extra loop GDN layers.
  std::vector<int> with_extra = layers;
  with_extra.push_back(1004);
  with_extra.push_back(1000);
  const FixedStateSlabPlan extra_plan = PlanFixedStateSlab(with_extra, kPendBytes16);
  const size_t extra_logical =
      size_t(expected_gdn_layers + 2) * (kGdnStateBytes + kGdnHistBytes + kPendBytes16) + kPleRingBytes;
  assert(extra_plan.total_bytes == extra_logical);
  assert(extra_plan.layers.back().layer == 1004);
  CheckAlignedAndDisjoint(extra_plan, kPendBytes16);

  // Allocate an aligned host buffer for a small subset (3 GDN layers) and verify pointer binding and round-trip.
  const FixedStateSlabPlan small_plan = PlanFixedStateSlab({5, 0, 2}, kPendBytes8);
  CheckAlignedAndDisjoint(small_plan, kPendBytes8);
  void* raw = nullptr;
  const int rc = posix_memalign(&raw, kFixedStateSlabAlign, small_plan.total_bytes);
  assert(rc == 0 && raw != nullptr);
  std::memset(raw, 0, small_plan.total_bytes);

  FakeSlabState state;
  BindFixedStateSlab(state, static_cast<uint8_t*>(raw), small_plan);
  assert(state.gstate.size() == 3 && state.ghist.size() == 3 && state.gpend.size() == 3);
  assert(reinterpret_cast<uintptr_t>(state.ple_ring) % kFixedStateSlabAlign == 0);

  // VisitFixedState order must match strictly increasing contiguous slab offsets.
  size_t cursor = 0;
  int span_index = 0;
  VisitFixedState(state, kPendBytes8, [&](const void* ptr, size_t bytes) {
    assert(reinterpret_cast<uintptr_t>(ptr) % kFixedStateSlabAlign == 0);
    assert(static_cast<const uint8_t*>(ptr) == static_cast<const uint8_t*>(raw) + cursor);
    cursor += bytes;
    ++span_index;
  });
  assert(span_index == 10);
  assert(cursor == small_plan.total_bytes);
  assert(FixedStateMatches(state, kPendBytes8, small_plan.total_bytes));

  // Write distinct sentinels at start and end of every sub-buffer and verify zero cross-buffer aliasing.
  uint32_t tag = 0x1000u;
  auto stamp = [&](float* ptr, size_t bytes) {
    auto* words = reinterpret_cast<uint32_t*>(ptr);
    const size_t count = bytes / sizeof(uint32_t);
    words[0] = tag;
    words[count / 2] = tag ^ 0x55AA55AAu;
    words[count - 1] = tag ^ 0xA5A5A5A5u;
    ++tag;
  };
  for (int l : {0, 2, 5}) stamp(state.gstate.at(l), kGdnStateBytes);
  for (int l : {0, 2, 5}) stamp(state.ghist.at(l), kGdnHistBytes);
  for (int l : {0, 2, 5}) stamp(state.gpend.at(l), kPendBytes8);
  stamp(state.ple_ring, kPleRingBytes);

  uint32_t expected_tag = 0x1000u;
  VisitFixedState(state, kPendBytes8, [&](const void* ptr, size_t bytes) {
    const auto* words = reinterpret_cast<const uint32_t*>(ptr);
    const size_t count = bytes / sizeof(uint32_t);
    assert(words[0] == expected_tag);
    assert(words[count / 2] == (expected_tag ^ 0x55AA55AAu));
    assert(words[count - 1] == (expected_tag ^ 0xA5A5A5A5u));
    ++expected_tag;
  });
  assert(expected_tag == tag);
  std::free(raw);
}

void TestUnalignedPendAndEmptyLayers() {
  // Unaligned pend_bytes must still produce 256-byte-aligned disjoint sub-buffers.
  constexpr size_t kOddPend = 260;
  const FixedStateSlabPlan plan = PlanFixedStateSlab({0, 1}, kOddPend);
  CheckAlignedAndDisjoint(plan, kOddPend);
  const size_t logical = 2 * (kGdnStateBytes + kGdnHistBytes + kOddPend) + kPleRingBytes;
  assert(plan.total_bytes > logical);
  assert(plan.layers[1].gpend - plan.layers[0].gpend == AlignFixedStateOffset(kOddPend));

  void* raw = nullptr;
  const int rc = posix_memalign(&raw, kFixedStateSlabAlign, plan.total_bytes);
  assert(rc == 0 && raw != nullptr);
  FakeSlabState state;
  BindFixedStateSlab(state, static_cast<uint8_t*>(raw), plan);
  assert(FixedStateMatches(state, kOddPend, logical));
  std::free(raw);

  // Zero GDN layers allocates only ple_ring at offset 0.
  const FixedStateSlabPlan ple_only = PlanFixedStateSlab({}, 0);
  assert(ple_only.layers.empty());
  assert(ple_only.ple_ring == 0);
  assert(ple_only.total_bytes == kPleRingBytes);
}

void TestValidationAndErrors() {
  ExpectThrows<std::invalid_argument>([] { (void)PlanFixedStateSlab({0, 1, 0}, 4096); });
  ExpectThrows<std::invalid_argument>([] { (void)PlanFixedStateSlab({0}, 0); });
  ExpectThrows<std::overflow_error>([] { (void)PlanFixedStateSlab({0}, SIZE_MAX - 16); });

  const FixedStateSlabPlan plan = PlanFixedStateSlab({0}, 4096);
  FakeSlabState state;
  ExpectThrows<std::invalid_argument>([&] { BindFixedStateSlab(state, nullptr, plan); });

  alignas(256) uint8_t scratch[512]{};
  ExpectThrows<std::invalid_argument>([&] { BindFixedStateSlab(state, scratch + 4, plan); });
}

struct MockFreeTracker {
  static inline int frees = 0;
  static inline void* last_freed = nullptr;
  static void Release(void* p) noexcept {
    ++frees;
    last_freed = p;
    std::free(p);
  }
};

void TestScopedSlabRaiiOnPartialFailure() {
  MockFreeTracker::frees = 0;
  MockFreeTracker::last_freed = nullptr;
  void* raw = nullptr;
  const int rc1 = posix_memalign(&raw, kFixedStateSlabAlign, 1024);
  assert(rc1 == 0 && raw != nullptr);
  bool caught = false;
  try {
    ScopedFixedSlab slab(static_cast<uint8_t*>(raw), 1024, &MockFreeTracker::Release);
    assert(slab.ptr == raw && slab.bytes == 1024);
    throw std::runtime_error("simulated QSA KV allocation failure");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  assert(caught);
  assert(MockFreeTracker::frees == 1);
  assert(MockFreeTracker::last_freed == raw);

  // Move constructor transfers ownership cleanly with a single release on destruction.
  MockFreeTracker::frees = 0;
  void* raw2 = nullptr;
  const int rc2 = posix_memalign(&raw2, kFixedStateSlabAlign, 512);
  assert(rc2 == 0 && raw2 != nullptr);
  {
    ScopedFixedSlab first(static_cast<uint8_t*>(raw2), 512, &MockFreeTracker::Release);
    ScopedFixedSlab second(std::move(first));
    assert(first.ptr == nullptr && first.bytes == 0);
    assert(second.ptr == raw2 && second.bytes == 512);
    second.Release();
    assert(MockFreeTracker::frees == 1);
    assert(second.ptr == nullptr && second.bytes == 0);
  }
  assert(MockFreeTracker::frees == 1);

  // Move assignment releases any previously owned slab and handles self-move safely.
  MockFreeTracker::frees = 0;
  void* raw3 = nullptr;
  void* raw4 = nullptr;
  const int rc3 = posix_memalign(&raw3, kFixedStateSlabAlign, 512);
  const int rc4 = posix_memalign(&raw4, kFixedStateSlabAlign, 768);
  assert(rc3 == 0 && raw3 != nullptr && rc4 == 0 && raw4 != nullptr);
  {
    ScopedFixedSlab dst(static_cast<uint8_t*>(raw3), 512, &MockFreeTracker::Release);
    ScopedFixedSlab src(static_cast<uint8_t*>(raw4), 768, &MockFreeTracker::Release);
    dst = std::move(src);
    assert(MockFreeTracker::frees == 1 && MockFreeTracker::last_freed == raw3);
    assert(src.ptr == nullptr && src.bytes == 0);
    assert(dst.ptr == raw4 && dst.bytes == 768);
    auto* alias = &dst;
    dst = std::move(*alias);
    assert(MockFreeTracker::frees == 1 && dst.ptr == raw4 && dst.bytes == 768);
  }
  assert(MockFreeTracker::frees == 2 && MockFreeTracker::last_freed == raw4);
}

}  // namespace

int main() {
  TestAlignmentHelper();
  TestTrunkLayoutAndRoundTrip();
  TestUnalignedPendAndEmptyLayers();
  TestValidationAndErrors();
  TestScopedSlabRaiiOnPartialFailure();
  return 0;
}
