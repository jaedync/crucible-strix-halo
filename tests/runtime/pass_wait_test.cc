// SPDX-License-Identifier: Apache-2.0
// Host unit tests for engine/runtime/pass_wait.h and its NemoChonk forwarding alias.
// Verifies state transitions, stream forwarding, Pause RAII, exception safety, move semantics, and fuzz invariants.
#include "../../engine/model/nemochonk/pass_wait.h"
#include "../../engine/runtime/pass_wait.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <type_traits>
#include <vector>

using crucible::runtime::kLongPassMinRows;
using crucible::runtime::PassWait;

namespace {

struct FakeStream {
  int id = 0;
  bool operator==(const FakeStream&) const = default;
};

struct FakeEvent {
  int records = 0;
  int ready_polls = 0;
  int polls_before_ready = 2;
  int left = 0;
  bool throw_on_record = false;
  bool throw_on_ready = false;
  int throw_on_ready_poll = 1;
  FakeStream bound_stream{0};
  std::vector<FakeStream> recorded_streams;

  FakeEvent() = default;
  explicit FakeEvent(FakeStream s) : bound_stream(s) {}

  void Record() { RecordOn(bound_stream); }

  void RecordOn(FakeStream s) {
    ++records;
    recorded_streams.push_back(s);
    if (throw_on_record) throw std::runtime_error("record failed");
    left = polls_before_ready;
  }

  bool Ready() {
    ++ready_polls;
    if (throw_on_ready && ready_polls == throw_on_ready_poll) {
      throw std::runtime_error("query failed");
    }
    if (left == 0) return true;
    --left;
    return false;
  }
};

static_assert(std::is_same_v<crucible::nemochonk::PassWait<FakeEvent>, crucible::runtime::PassWait<FakeEvent>>,
              "nemochonk::PassWait must remain an exact alias of runtime::PassWait");
static_assert(kLongPassMinRows == 256, "default long-pass threshold must stay above decode/verify batch sizes");

void TestIdleAndSingleSleep() {
  PassWait<FakeEvent> wait;
  assert(!wait.Pending());
  assert(wait.Sleep() == 0);
  assert(wait.GetEvent().records == 0);

  wait.Begin(true);
  assert(wait.Pending());
  assert(wait.Sleep() == 2);
  assert(!wait.Pending());
  assert(wait.GetEvent().records == 1);
  assert(wait.GetEvent().recorded_streams.size() == 1);
  assert(wait.GetEvent().recorded_streams[0] == FakeStream{0});

  // Second Sleep after completion is a no-op.
  assert(wait.Sleep() == 0);
  assert(wait.GetEvent().records == 1);
}

void TestImmediateReadyRecordsOnceAndSleepsZero() {
  PassWait<FakeEvent> wait;
  wait.GetEvent().polls_before_ready = 0;
  wait.Begin(true);
  assert(wait.Sleep() == 0);
  assert(!wait.Pending());
  assert(wait.GetEvent().records == 1);
  assert(wait.GetEvent().ready_polls == 1);
}

void TestShortPassClearsLongPass() {
  PassWait<FakeEvent> wait;
  wait.Begin(512 >= kLongPassMinRows);
  assert(wait.Pending());
  // Decode step resets pending state so it never inherits a long-pass sleep.
  wait.Begin(1 >= kLongPassMinRows);
  assert(!wait.Pending());
  assert(wait.Sleep() == 0);
  assert(wait.GetEvent().records == 0);

  // Boundary checks around kLongPassMinRows.
  wait.Begin((kLongPassMinRows - 1) >= kLongPassMinRows);
  assert(!wait.Pending());
  wait.Begin(kLongPassMinRows >= kLongPassMinRows);
  assert(wait.Pending());
}

void TestStreamForwardingAndPause() {
  PassWait<FakeEvent> wait(FakeStream{7});
  wait.Begin(true);
  assert(wait.Sleep(FakeStream{42}) == 2);
  assert(wait.GetEvent().records == 1);
  assert(wait.GetEvent().recorded_streams.back() == FakeStream{42});

  // Pause on a non-default stream sleeps for queued work, lets inner decode run without sleep, and restores outer state.
  wait.Begin(true);
  {
    const PassWait<FakeEvent>::Pause pause(wait, FakeStream{99});
    assert(!wait.Pending());
    assert(wait.GetEvent().records == 2);
    assert(wait.GetEvent().recorded_streams.back() == FakeStream{99});
    wait.Begin(false);
    assert(wait.Sleep(FakeStream{99}) == 0);
    assert(wait.GetEvent().records == 2);
  }
  assert(wait.Pending());
  assert(wait.Sleep(FakeStream{99}) == 2);
  assert(wait.GetEvent().records == 3);
}

void TestPauseExceptionSafetyAndNestedState() {
  PassWait<FakeEvent> wait;

  // Inner throw inside Pause restores outer pending_=true.
  wait.Begin(true);
  bool caught = false;
  try {
    const PassWait<FakeEvent>::Pause pause(wait);
    wait.Begin(false);
    throw std::runtime_error("inner decode fault");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  assert(caught);
  assert(wait.Pending());
  assert(wait.Sleep() == 2);
  assert(wait.GetEvent().records == 2);

  // Outer short pass: Pause does not record or sleep, and restores pending_=false even if inner called Begin(true).
  wait.Begin(false);
  {
    const PassWait<FakeEvent>::Pause pause(wait);
    assert(wait.GetEvent().records == 2);
    wait.Begin(true);
  }
  assert(!wait.Pending());
  assert(wait.Sleep() == 0);
  assert(wait.GetEvent().records == 2);
}

void TestErrorDuringRecordOrReadyClearsPending() {
  {
    PassWait<FakeEvent> wait;
    wait.GetEvent().throw_on_record = true;
    wait.Begin(true);
    bool caught = false;
    try {
      (void)wait.Sleep();
    } catch (const std::runtime_error&) {
      caught = true;
    }
    assert(caught);
    assert(!wait.Pending());
    // Subsequent cleanup Sleep must not re-record on the faulted event.
    assert(wait.Sleep() == 0);
    assert(wait.GetEvent().records == 1);
  }
  {
    PassWait<FakeEvent> wait;
    wait.GetEvent().polls_before_ready = 3;
    wait.GetEvent().throw_on_ready = true;
    wait.GetEvent().throw_on_ready_poll = 2;
    wait.Begin(true);
    bool caught = false;
    try {
      (void)wait.Sleep();
    } catch (const std::runtime_error&) {
      caught = true;
    }
    assert(caught);
    assert(!wait.Pending());
    assert(wait.Sleep() == 0);
    assert(wait.GetEvent().records == 1);
  }
}

void TestMoveSemantics() {
  PassWait<FakeEvent> a(FakeStream{3});
  a.Begin(true);
  PassWait<FakeEvent> b(std::move(a));
  assert(!a.Pending());
  assert(a.Sleep() == 0);
  assert(b.Pending());
  assert(b.Sleep() == 2);
  assert(b.GetEvent().records == 1);
  assert(b.GetEvent().recorded_streams[0] == FakeStream{3});

  PassWait<FakeEvent> c;
  b.Begin(true);
  c = std::move(b);
  assert(!b.Pending());
  assert(c.Pending());
  assert(c.Sleep(FakeStream{11}) == 2);
  assert(c.GetEvent().recorded_streams.back() == FakeStream{11});
}

void TestStateMachineFuzz() {
  PassWait<FakeEvent> wait;
  wait.GetEvent().polls_before_ready = 0;  // Zero sleep duration so 1,000 steps run instantaneously.
  bool expected_pending = false;
  int expected_records = 0;
  uint64_t rng = 0x9e3779b97f4a7c15ULL;
  auto next_u32 = [&] {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
  };

  for (int step = 0; step < 1000; ++step) {
    const uint32_t op = next_u32() % 5;
    if (op == 0) {
      const bool long_pass = (next_u32() & 1u) != 0u;
      wait.Begin(long_pass);
      expected_pending = long_pass;
    } else if (op == 1) {
      const long sleeps = wait.Sleep();
      assert(sleeps == 0);
      if (expected_pending) ++expected_records;
      expected_pending = false;
    } else if (op == 2) {
      const FakeStream s{static_cast<int>(next_u32() % 8)};
      const long sleeps = wait.Sleep(s);
      assert(sleeps == 0);
      if (expected_pending) {
        ++expected_records;
        assert(wait.GetEvent().recorded_streams.back() == s);
      }
      expected_pending = false;
    } else if (op == 3) {
      const bool saved = expected_pending;
      const FakeStream s{static_cast<int>(next_u32() % 8)};
      {
        const PassWait<FakeEvent>::Pause pause(wait, s);
        if (saved) ++expected_records;
        assert(!wait.Pending());
        wait.Begin((next_u32() & 1u) != 0u);
      }
      expected_pending = saved;
    } else {
      const bool saved = expected_pending;
      try {
        const PassWait<FakeEvent>::Pause pause(wait);
        if (saved) ++expected_records;
        wait.Begin(false);
        throw std::runtime_error("fuzz unwind");
      } catch (const std::runtime_error&) {
      }
      expected_pending = saved;
    }
    assert(wait.Pending() == expected_pending);
    assert(wait.GetEvent().records == expected_records);
  }
}

void TestNonThrowingCreateFailureDoesNotCascade() {
  // Simulates FatalMode::kRecord where event creation records an error and returns without throwing.
  struct NullHandleEvent {
    int create_attempts = 0;
    int record_calls = 0;
    int ready_calls = 0;
    bool handle_valid = false;

    void Record() { RecordOn(0); }
    void RecordOn(int) {
      if (!handle_valid) {
        ++create_attempts;
        if (!handle_valid) return;
      }
      ++record_calls;
    }
    bool Ready() {
      ++ready_calls;
      if (!handle_valid) return true;
      return true;
    }
  };

  PassWait<NullHandleEvent> wait;
  wait.Begin(true);
  assert(wait.Sleep(1) == 0);
  assert(!wait.Pending());
  assert(wait.GetEvent().create_attempts == 1);
  assert(wait.GetEvent().record_calls == 0);
  assert(wait.GetEvent().ready_calls == 1);
}

}  // namespace

int main() {
  TestIdleAndSingleSleep();
  TestImmediateReadyRecordsOnceAndSleepsZero();
  TestShortPassClearsLongPass();
  TestStreamForwardingAndPause();
  TestPauseExceptionSafetyAndNestedState();
  TestErrorDuringRecordOrReadyClearsPending();
  TestMoveSemantics();
  TestStateMachineFuzz();
  TestNonThrowingCreateFailureDoesNotCascade();
  std::puts("pass_wait_test: PASS");
  return 0;
}
