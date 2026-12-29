// CPU unit and concurrency tests for UMA zero-copy coherent ring (engine/gfx1151/uma_ring.h).
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "../engine/gfx1151/uma_ring.h"

namespace {

using crucible::uma::kUmaDefaultSlots;
using crucible::uma::kUmaErrProducer;
using crucible::uma::kUmaErrTimeout;
using crucible::uma::kUmaWaitMaxPolls;
using crucible::uma::UmaRingConfig;
using crucible::uma::UmaRingState;
using crucible::uma::UmaRingStatus;
using crucible::uma::UmaSeqReached;
using crucible::uma::UmaWaitPoll;

void TestConfigValidation() {
  UmaRingConfig ok{2, 1024};
  assert(ok.Validate() == UmaRingStatus::kOk);

  UmaRingConfig bad_slots_zero{0, 1024};
  assert(bad_slots_zero.Validate() == UmaRingStatus::kInvalidSlots);

  UmaRingConfig bad_slots_one{1, 1024};
  assert(bad_slots_one.Validate() == UmaRingStatus::kInvalidSlots);

  UmaRingConfig bad_cap{2, 0};
  assert(bad_cap.Validate() == UmaRingStatus::kInvalidCapacity);
}

void TestWrapSafeSequenceReached() {
  assert(UmaSeqReached(0u, 0u));
  assert(UmaSeqReached(1u, 1u));
  assert(!UmaSeqReached(0u, 1u));
  assert(UmaSeqReached(0xFFFFFFFFu, 0xFFFFFFFEu));
  assert(!UmaSeqReached(0xFFFFFFFEu, 0xFFFFFFFFu));
  // Rollover across 2^32 boundary
  assert(UmaSeqReached(0u, 0xFFFFFFFFu));
  assert(UmaSeqReached(5u, 0xFFFFFFFDu));
  assert(!UmaSeqReached(0xFFFFFFFFu, 0u));
  assert(!UmaSeqReached(0xFFFFFFFEu, 2u));
}

void TestPingPongSlotAllocationAndBounds() {
  UmaRingState state(UmaRingConfig{kUmaDefaultSlots, 64});
  // Capacity overflow rejected cleanly
  uint32_t seq = 0;
  int slot = -1;
  assert(state.AcquireNext(65, &slot, &seq) == UmaRingStatus::kCapacityExceeded);
  assert(state.AcquireNext(0, &slot, &seq) == UmaRingStatus::kInvalidCount);

  // Ping-pong alternation across 100 steps including uint32_t rollover
  state.SetNextSeqForTest(0xFFFFFFF0u);
  for (int i = 0; i < 100; ++i) {
    assert(state.AcquireNext(32, &slot, &seq) == UmaRingStatus::kOk);
    assert(slot == (i % kUmaDefaultSlots));
    const uint32_t expected_seq = static_cast<uint32_t>(0xFFFFFFF0u + static_cast<uint32_t>(i));
    assert(seq == expected_seq);
    assert(!UmaSeqReached(state.PublishedSeq(slot), seq));
    state.MarkPublished(slot, seq);
    assert(UmaSeqReached(state.PublishedSeq(slot), seq));
  }
}

void TestWaitTimeoutAndErrorPropagation() {
  enum class Publish { kReady, kErrorOnly, kErrorThenReady };
  constexpr uint32_t kPolls = 4;
  constexpr uint32_t kTarget = 0u;  // First sequence after rollover.
  // Try each publication on every poll, including one past the deadline.
  for (const auto event : {Publish::kReady, Publish::kErrorOnly, Publish::kErrorThenReady}) {
    for (uint32_t at = 0; at <= kPolls; ++at) {
      uint32_t spins = 0, attempts = 0;
      std::atomic<uint32_t> error{0u};
      auto load_seq = [&] {
        if (spins < at) return kTarget - 1u;
        // A check before the sequence load would miss a simultaneous failure.
        if (event != Publish::kReady) error.store(kUmaErrProducer, std::memory_order_release);
        return event == Publish::kErrorOnly ? kTarget - 1u : kTarget;
      };
      auto cas_error = [&](uint32_t& expected, uint32_t desired) {
        ++attempts;
        return error.compare_exchange_strong(expected, desired);
      };
      const uint32_t result = UmaWaitPoll(load_seq, [&] { return error.load(std::memory_order_acquire); },
                                          cas_error, kTarget, kPolls, [&] { ++spins; });
      const bool timeout = at == kPolls;
      const uint32_t expected = timeout ? kUmaErrTimeout : (event == Publish::kReady ? 0u : kUmaErrProducer);
      assert(result == expected);
      assert(error.load() == expected);
      assert(attempts == (timeout ? 1u : 0u));
      assert(spins == (timeout ? kPolls - 1u : at));
    }
  }
}

void TestProducerWinsTimeoutRace() {
  std::atomic<uint32_t> error{0u};
  std::atomic<uint32_t> ready{0u};
  auto cas_error = [&](uint32_t& expected, uint32_t desired) {
    // Force publication between the last clean error load and the timeout CAS.
    std::thread producer([&] {
      error.store(kUmaErrProducer, std::memory_order_release);
      ready.store(1u, std::memory_order_release);
    });
    producer.join();
    return error.compare_exchange_strong(expected, desired, std::memory_order_acq_rel);
  };
  const uint32_t result = UmaWaitPoll([&] { return ready.load(std::memory_order_acquire); },
                                      [&] { return error.load(std::memory_order_acquire); },
                                      cas_error, 1u, 1u, [] { assert(false); });
  assert(result == kUmaErrProducer);
  assert(error.load() == kUmaErrProducer);
}

void TestPoisonedRingRejectsAcquisition() {
  for (uint32_t error : {kUmaErrProducer, kUmaErrTimeout}) {
    UmaRingState state({2, 64});
    int slot = -1;
    uint32_t seq = 0;
    assert(state.ErrorCode() == 0u);
    assert(state.AcquireNext(1, &slot, &seq) == UmaRingStatus::kOk);
    state.MarkError(error);
    state.MarkError(0u);
    state.MarkError(kUmaErrTimeout);
    assert(state.ErrorCode() == error);
    assert(state.AcquireNext(1, &slot, &seq) == UmaRingStatus::kError);
    assert(slot == 0 && seq == 1u);
  }
}

void TestConcurrentProducerConsumerZeroCopy() {
  constexpr int kSlots = 2;
  constexpr size_t kWords = 256;
  constexpr int kSteps = 4000;

  UmaRingState state(UmaRingConfig{kSlots, kWords});
  std::vector<uint16_t> backing(kSlots * kWords, 0);
  std::atomic<uint32_t> error{0u};
  std::atomic<uint32_t> ready_seq[kSlots];
  std::atomic<uint32_t> consumed_seq[kSlots];
  for (int s = 0; s < kSlots; ++s) {
    ready_seq[s].store(0u, std::memory_order_relaxed);
    consumed_seq[s].store(0u, std::memory_order_relaxed);
  }

  // Producer fills slot payload and publishes release seq; consumer polls acquire seq and verifies exact bytes.
  std::thread consumer([&]() {
    for (int step = 1; step <= kSteps; ++step) {
      const int slot = (step - 1) % kSlots;
      const uint32_t target = static_cast<uint32_t>(step);
      const uint32_t result = UmaWaitPoll(
          [&] { return ready_seq[slot].load(std::memory_order_acquire); },
          [&] { return error.load(std::memory_order_acquire); },
          [&](uint32_t& expected, uint32_t desired) { return error.compare_exchange_strong(expected, desired); },
          target, kUmaWaitMaxPolls, [] { std::this_thread::yield(); });
      assert(result == 0u);
      const uint16_t* ptr = backing.data() + static_cast<size_t>(slot) * kWords;
      for (size_t w = 0; w < kWords; ++w) {
        const uint16_t want = static_cast<uint16_t>((step * 131 + w * 17) & 0xFFFFu);
        assert(ptr[w] == want);
      }
      consumed_seq[slot].store(target, std::memory_order_release);
    }
  });

  for (int step = 1; step <= kSteps; ++step) {
    int slot = -1;
    uint32_t seq = 0;
    assert(state.AcquireNext(kWords, &slot, &seq) == UmaRingStatus::kOk);
    // Wait until consumer finished prior use of this slot (if any)
    if (step > kSlots) {
      const uint32_t prev_target = static_cast<uint32_t>(step - kSlots);
      while (!UmaSeqReached(consumed_seq[slot].load(std::memory_order_acquire), prev_target)) {
        std::this_thread::yield();
      }
    }
    uint16_t* ptr = backing.data() + static_cast<size_t>(slot) * kWords;
    for (size_t w = 0; w < kWords; ++w) {
      ptr[w] = static_cast<uint16_t>((step * 131 + w * 17) & 0xFFFFu);
    }
    state.MarkPublished(slot, seq);
    ready_seq[slot].store(seq, std::memory_order_release);
  }
  consumer.join();
}

}  // namespace

int main() {
  TestConfigValidation();
  TestWrapSafeSequenceReached();
  TestPingPongSlotAllocationAndBounds();
  TestWaitTimeoutAndErrorPropagation();
  TestProducerWinsTimeoutRace();
  TestPoisonedRingRejectsAcquisition();
  TestConcurrentProducerConsumerZeroCopy();
  std::printf("uma_ring_test: PASS (7 suites, 4000 concurrent ping-pong steps)\n");
  return 0;
}
