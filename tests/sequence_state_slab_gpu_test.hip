// Live GPU verification for SequenceState fixed-state slab coalescing (Qwen4 and Flash-Next).
// Verifies:
//   1. Single 256-byte-aligned contiguous device slab backing all owned gstate, ghist, gpend, and ple_ring buffers.
//   2. Live hipMemGetInfo savings (1 slot and 16 slots) vs legacy per-buffer hipMalloc.
//   3. Device kernel non-overlap stamp, snapshot save/restore bit-exact round-trip, and single-memset Reset().
//   4. Borrowed loop-layer Reset() and non-owning teardown safety, plus owned extra loop layers in-slab.
#include "../engine/runtime/sequence_state.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

using namespace crucible;

namespace {

__global__ void StampBufferKernel(uint32_t* dst, size_t words, uint32_t tag) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx == 0) dst[0] = tag;
  if (idx == 1 && words > 2) dst[words / 2] = tag ^ 0x55AA55AAu;
  if (idx == 2 && words > 1) dst[words - 1] = tag ^ 0xA5A5A5A5u;
}

__global__ void CheckZeroKernel(const uint32_t* src, size_t words, unsigned* nonzero_count) {
  const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < words; i += stride) {
    if (src[i] != 0u) atomicAdd(nonzero_count, 1u);
  }
}

Model MakeStubModel() {
  Model m{};
  for (int l = 0; l < kLayers; ++l) m.L[l].attn = IsQsa(l);
  return m;
}

size_t QueryFreeBytes() {
  HIP_OK(hipDeviceSynchronize());
  size_t free_b = 0, total_b = 0;
  HIP_OK(hipMemGetInfo(&free_b, &total_b));
  return free_b;
}

struct AllocMeasurement {
  size_t alloc_count = 0;
  size_t requested_bytes = 0;
  size_t consumed_bytes = 0;
};

AllocMeasurement MeasureLegacySeparateFixed(int slots, size_t gdn_layers, size_t pend_bytes) {
  const size_t before = QueryFreeBytes();
  std::vector<void*> ptrs;
  ptrs.reserve(size_t(slots) * (gdn_layers * 3 + 1));
  size_t requested = 0;
  auto alloc_one = [&](size_t bytes) {
    void* p = nullptr;
    HIP_OK(hipMalloc(&p, bytes));
    HIP_OK(hipMemset(p, 0, bytes));
    ptrs.push_back(p);
    requested += bytes;
  };
  for (int s = 0; s < slots; ++s) {
    for (size_t l = 0; l < gdn_layers; ++l) {
      alloc_one(kGdnStateBytes);
      alloc_one(kGdnHistBytes);
      alloc_one(pend_bytes);
    }
    alloc_one(kPleRingBytes);
  }
  const size_t after = QueryFreeBytes();
  const size_t consumed = before > after ? (before - after) : 0;
  for (void* p : ptrs) HIP_OK(hipFree(p));
  HIP_OK(hipDeviceSynchronize());
  return {ptrs.size(), requested, consumed};
}

AllocMeasurement MeasureCoalescedFixedSlab(int slots, size_t gdn_layers, size_t pend_bytes) {
  std::vector<int> layers;
  layers.reserve(gdn_layers);
  for (int l = 0; l < kLayers; ++l) {
    if (!IsQsa(l)) layers.push_back(l);
  }
  const FixedStateSlabPlan plan = PlanFixedStateSlab(layers, pend_bytes);
  const size_t before = QueryFreeBytes();
  std::vector<void*> ptrs;
  ptrs.reserve(size_t(slots));
  for (int s = 0; s < slots; ++s) {
    void* p = nullptr;
    HIP_OK(hipMalloc(&p, plan.total_bytes));
    HIP_OK(hipMemset(p, 0, plan.total_bytes));
    ptrs.push_back(p);
  }
  const size_t after = QueryFreeBytes();
  const size_t consumed = before > after ? (before - after) : 0;
  for (void* p : ptrs) HIP_OK(hipFree(p));
  HIP_OK(hipDeviceSynchronize());
  return {ptrs.size(), plan.total_bytes * size_t(slots), consumed};
}

AllocMeasurement MeasureSequenceStates(const Model& m, int slots, int ctx) {
  const size_t before = QueryFreeBytes();
  std::vector<std::unique_ptr<SequenceState>> states;
  states.reserve(size_t(slots));
  for (int s = 0; s < slots; ++s) {
    states.push_back(std::make_unique<SequenceState>(m, ctx, /*compact=*/true, /*mtp_rows=*/0));
  }
  const size_t after = QueryFreeBytes();
  const size_t consumed = before > after ? (before - after) : 0;
  const size_t requested = SequenceState::Bytes(ctx, /*compact=*/true, /*mtp=*/false) * size_t(slots);
  states.clear();
  HIP_OK(hipDeviceSynchronize());
  return {size_t(slots), requested, consumed};
}

void VerifySlabInvariantsAndRoundTrip(const Model& m) {
  SequenceState state(m, /*ctx=*/128, /*compact=*/true);
  const size_t expected_fixed = SequenceState::FixedBytes();
  assert(state.FixedSlabBase() != nullptr);
  assert(state.FixedSlabBytes() == expected_fixed);
  assert((reinterpret_cast<uintptr_t>(state.FixedSlabBase()) & (kFixedStateSlabAlign - 1)) == 0);

  const auto spans = state.FixedSpans();
  const size_t expected_gdn_layers = size_t(kLayers - kLayers / kQsaPeriod);
  assert(spans.size() == expected_gdn_layers * 3 + 1);

  const uint8_t* base = state.FixedSlabBase();
  size_t cursor = 0;
  uint32_t tag = 0x2000u;
  for (const auto& span : spans) {
    const auto addr = reinterpret_cast<uintptr_t>(span.pointer);
    assert((addr & (kFixedStateSlabAlign - 1)) == 0);
    assert(static_cast<const uint8_t*>(span.pointer) == base + cursor);
    cursor += span.bytes;
    StampBufferKernel<<<1, 32>>>(const_cast<uint32_t*>(static_cast<const uint32_t*>(span.pointer)),
                                 span.bytes / sizeof(uint32_t), tag++);
  }
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());
  assert(cursor == expected_fixed);

  // Snapshot save (D2H across FixedSpans), Reset() (single hipMemset), verify all-zero, then restore (H2D).
  std::vector<uint8_t> snapshot(expected_fixed, 0);
  size_t off = 0;
  for (const auto& span : spans) {
    HIP_OK(hipMemcpy(snapshot.data() + off, span.pointer, span.bytes, hipMemcpyDeviceToHost));
    off += span.bytes;
  }
  assert(off == expected_fixed);

  // Check stamped sentinels in the saved snapshot before Reset().
  off = 0;
  uint32_t check_tag = 0x2000u;
  for (const auto& span : spans) {
    const auto* words = reinterpret_cast<const uint32_t*>(snapshot.data() + off);
    const size_t nwords = span.bytes / sizeof(uint32_t);
    assert(words[0] == check_tag);
    assert(words[nwords / 2] == (check_tag ^ 0x55AA55AAu));
    assert(words[nwords - 1] == (check_tag ^ 0xA5A5A5A5u));
    off += span.bytes;
    ++check_tag;
  }

  // Attach a borrowed GDN layer, stamp it non-zero, then call Reset().
  float* borrowed_gstate = Zeros<float>(kGdnStateBytes / sizeof(float));
  float* borrowed_ghist = Zeros<float>(kGdnHistBytes / sizeof(float));
  float* borrowed_gpend = Zeros<float>(SequenceState::PendBytes() / sizeof(float));
  StampBufferKernel<<<1, 32>>>(reinterpret_cast<uint32_t*>(borrowed_gstate), kGdnStateBytes / sizeof(uint32_t), 0xBEEFu);
  StampBufferKernel<<<1, 32>>>(reinterpret_cast<uint32_t*>(borrowed_ghist), kGdnHistBytes / sizeof(uint32_t), 0xCAFEu);
  HIP_OK(hipDeviceSynchronize());
  state.AttachBorrowedGdn(kAddonLoopStateBase, borrowed_gstate, borrowed_ghist, borrowed_gpend);
  state.Reset();

  // Verify entire owned slab AND borrowed gstate/ghist are all-zero on GPU.
  unsigned* d_nonzero = Zeros<unsigned>(1);
  CheckZeroKernel<<<80, 256>>>(reinterpret_cast<const uint32_t*>(state.FixedSlabBase()),
                               state.FixedSlabBytes() / sizeof(uint32_t), d_nonzero);
  CheckZeroKernel<<<80, 256>>>(reinterpret_cast<const uint32_t*>(borrowed_gstate),
                               kGdnStateBytes / sizeof(uint32_t), d_nonzero);
  CheckZeroKernel<<<80, 256>>>(reinterpret_cast<const uint32_t*>(borrowed_ghist),
                               kGdnHistBytes / sizeof(uint32_t), d_nonzero);
  unsigned nonzero = 999u;
  HIP_OK(hipMemcpy(&nonzero, d_nonzero, sizeof(unsigned), hipMemcpyDeviceToHost));
  HIP_OK(hipFree(d_nonzero));
  assert(nonzero == 0u);

  // Detach borrowed layers, restore snapshot into owned spans, and verify bit-exact round-trip.
  state.DetachBorrowedLayers();
  off = 0;
  for (const auto& span : spans) {
    HIP_OK(hipMemcpy(const_cast<void*>(span.pointer), snapshot.data() + off, span.bytes, hipMemcpyHostToDevice));
    off += span.bytes;
  }
  std::vector<uint8_t> roundtrip(expected_fixed, 0);
  HIP_OK(hipMemcpy(roundtrip.data(), state.FixedSlabBase(), expected_fixed, hipMemcpyDeviceToHost));
  assert(roundtrip == snapshot);

  // Re-attach borrowed layers right before destruction to verify ~SequenceState() detaches without freeing them.
  state.AttachBorrowedGdn(kAddonLoopStateBase, borrowed_gstate, borrowed_ghist, borrowed_gpend);
  {
    SequenceState extra_state(m, /*ctx=*/128, /*compact=*/true, /*mtp_rows=*/0, {{1000, false}, {1004, false}});
    assert(extra_state.FixedSlabBytes() == SequenceState::FixedBytesWithExtra(2));
    assert(extra_state.gstate.contains(1000) && extra_state.gstate.contains(1004));
    for (const auto& span : extra_state.FixedSpans()) {
      const auto* p = static_cast<const uint8_t*>(span.pointer);
      assert(p >= extra_state.FixedSlabBase() &&
             p + span.bytes <= extra_state.FixedSlabBase() + extra_state.FixedSlabBytes());
      assert((reinterpret_cast<uintptr_t>(p) & (kFixedStateSlabAlign - 1)) == 0);
    }
  }
  // Destroy state explicitly by moving scope? state is destroyed at function exit; test borrowed validity below.
  {
    auto temp = std::make_unique<SequenceState>(m, /*ctx=*/128, /*compact=*/true);
    temp->AttachBorrowedGdn(kAddonLoopStateBase, borrowed_gstate, borrowed_ghist, borrowed_gpend);
    temp.reset();
  }
  // Borrowed buffers must still be valid and freeable after temp was destroyed.
  uint32_t probe_word = 1u;
  HIP_OK(hipMemcpy(&probe_word, borrowed_gstate, sizeof(uint32_t), hipMemcpyDeviceToHost));
  assert(probe_word == 0u);
  state.DetachBorrowedLayers();
  HIP_OK(hipFree(borrowed_gstate));
  HIP_OK(hipFree(borrowed_ghist));
  HIP_OK(hipFree(borrowed_gpend));
}

}  // namespace

int main() {
  const Model m = MakeStubModel();
  const size_t gdn_layers = size_t(kLayers - kLayers / kQsaPeriod);
  const size_t pend_bytes = SequenceState::PendBytes();

  // Warm up HIP runtime context before hipMemGetInfo deltas.
  {
    void* warm = nullptr;
    HIP_OK(hipMalloc(&warm, 4096));
    HIP_OK(hipFree(warm));
    HIP_OK(hipDeviceSynchronize());
  }

  VerifySlabInvariantsAndRoundTrip(m);
  std::printf("ok   slab invariants, alignment, snapshot round-trip, Reset(), borrowed/extra loop layers\n");

  const char* model_name =
#ifdef QWEN4_MODEL_TARGET
      "Qwen4-35B-A3B";
#else
      "Flash-Next";
#endif

  for (int slots : {1, 16}) {
    const auto legacy = MeasureLegacySeparateFixed(slots, gdn_layers, pend_bytes);
    const auto coalesced = MeasureCoalescedFixedSlab(slots, gdn_layers, pend_bytes);
    const auto full_state = MeasureSequenceStates(m, slots, /*ctx=*/128);
    const int64_t saved_bytes = int64_t(legacy.consumed_bytes) - int64_t(coalesced.consumed_bytes);
    const double saved_mib = double(saved_bytes) / (1024.0 * 1024.0);
    std::printf(
        "%s slots=%2d | legacy(%4zu allocs): req=%zu used=%zu | slab(%2zu allocs): req=%zu used=%zu | saved=%.2f MiB | SequenceState(ctx=128,compact): req=%zu used=%zu\n",
        model_name, slots, legacy.alloc_count, legacy.requested_bytes, legacy.consumed_bytes,
        coalesced.alloc_count, coalesced.requested_bytes, coalesced.consumed_bytes, saved_mib,
        full_state.requested_bytes, full_state.consumed_bytes);
    assert(legacy.requested_bytes == coalesced.requested_bytes);
#ifdef QWEN4_MODEL_TARGET
    const double min_saved_mib = slots == 1 ? 55.0 : 900.0;
#else
    const double min_saved_mib = slots == 1 ? 30.0 : 500.0;
#endif
    assert(saved_mib >= min_saved_mib);
  }
  std::printf("PASS %s sequence_state_slab_gpu_test\n", model_name);
  return 0;
}
