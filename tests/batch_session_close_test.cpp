// CPU unit test for BatchSession::Close poisoning invariants (engine/serve/batch_session_publish.h).
// Proves throws inside kv_pool_->ReleaseSlot or spec_.close poison the session instead of leaving
// an unpoisoned zombie slot, while closing an inactive ID remains a non-poisoning invalid_argument.
#include "batch_mock_engine.h"
#include "mock_qsa_kv_slab.h"

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using crucible::BatchSession;
using crucible::BatchSpecHooks;
using crucible::MockQsaKvSlab;
using crucible::QsaKvPoolOptions;
using crucible::QsaUnifiedKvController;
using crucible::ServeRequest;

constexpr size_t kPageBytes = 64 * 16;
constexpr size_t kStateBytes = 256;

struct PagedMockEngine : MockEngine {
  PagedMockEngine() {
    context = 512;
    prefill_rows = 64;
  }
  void RestorePagedPrefixState(int, std::span<const int>) {}
};

QsaKvPoolOptions MakePoolOptions(int slots) {
  QsaKvPoolOptions opts;
  opts.max_slots = slots;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.max_segments = 2;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kStateBytes;
  opts.cache_budget_bytes = 16 * kStateBytes;
  return opts;
}

ServeRequest MakeRequest(int seed, int max_tokens = 4, int spec = 0) {
  ServeRequest req;
  req.ids.reserve(64);
  for (int i = 0; i < 64; ++i) req.ids.push_back((seed + i) % 16);
  req.max_tokens = max_tokens;
  req.spec = spec;
  return req;
}

template <class Fn>
std::string ExpectRuntimeError(Fn&& fn) {
  try {
    fn();
  } catch (const std::runtime_error& err) {
    return err.what();
  }
  assert(false && "expected std::runtime_error");
  return {};
}

template <class Fn>
void ExpectInvalidArgument(Fn&& fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  }
  assert(false && "expected std::invalid_argument");
}

void TestUnknownIdDoesNotPoison() {
  PagedMockEngine engine;
  MockQsaKvSlab slab(kPageBytes, kStateBytes, 2);
  QsaUnifiedKvController pool(slab, MakePoolOptions(2));
  BatchSession<PagedMockEngine> session(engine, 2);
  session.SetUnifiedKvPool(&pool);

  ExpectInvalidArgument([&] { session.Close(999); });
  assert(!session.Poisoned());

  // Session remains healthy for subsequent requests.
  session.Open(1, MakeRequest(1), /*deferred=*/true);
  assert(session.Active() == 1);
  assert(pool.SlotActive(0));
  session.Close(1);
  assert(!session.Poisoned());
  assert(session.Active() == 0);
  assert(!pool.SlotActive(0));
}

void TestReleaseSlotThrowPoisonsSession() {
  PagedMockEngine engine;
  MockQsaKvSlab slab(kPageBytes, kStateBytes, 2);
  QsaUnifiedKvController pool(slab, MakePoolOptions(2));
  BatchSession<PagedMockEngine> session(engine, 2);
  session.SetUnifiedKvPool(&pool);

  session.Open(1, MakeRequest(3), /*deferred=*/true);
  assert(session.Active() == 1);
  assert(pool.SlotActive(0));

  // Inject a failure during ReleaseSlot -> BindSlotPages(slot, {}, false).
  slab.fail_next_bind_ = true;
  const std::string close_err = ExpectRuntimeError([&] { session.Close(1); });
  assert(close_err.find("injected page upload failure") != std::string::npos);
  assert(session.Poisoned());

  // All subsequent operations must fail closed because the session is poisoned.
  const std::string open_err = ExpectRuntimeError([&] { session.Open(2, MakeRequest(7), /*deferred=*/true); });
  assert(open_err.find("uncertain") != std::string::npos);

  const std::string retry_close_err = ExpectRuntimeError([&] { session.Close(1); });
  assert(retry_close_err.find("uncertain") != std::string::npos);

  const std::string prefill_err = ExpectRuntimeError([&] { session.Prefill(1); });
  assert(prefill_err.find("uncertain") != std::string::npos);
}

void TestSpecCloseThrowPoisonsSession() {
  PagedMockEngine engine;
  BatchSession<PagedMockEngine> session(engine, 2);

  bool fail_close = false;
  int close_calls = 0;
  BatchSpecHooks spec;
  spec.check = [](const ServeRequest&) { return std::string{}; };
  spec.open = [](uint64_t, int, const ServeRequest&, size_t) {};
  spec.chunk = [](uint64_t, size_t, int, bool) {};
  spec.first = [](uint64_t, int) {};
  spec.step = [](uint64_t, int last, size_t, uint64_t) { return std::vector<int>{(last + 1) % 16}; };
  spec.close = [&](uint64_t) {
    ++close_calls;
    if (fail_close) throw std::runtime_error("injected spec close failure");
  };
  session.SetSpecHooks(std::move(spec));

  // Healthy speculative open/close first.
  session.Open(1, MakeRequest(2, /*max_tokens=*/4, /*spec=*/2), /*deferred=*/true);
  session.Close(1);
  assert(!session.Poisoned());
  assert(close_calls == 1);

  // Throw inside spec_.close during Close must poison the session.
  session.Open(2, MakeRequest(5, /*max_tokens=*/4, /*spec=*/2), /*deferred=*/true);
  fail_close = true;
  const std::string err = ExpectRuntimeError([&] { session.Close(2); });
  assert(err.find("injected spec close failure") != std::string::npos);
  assert(session.Poisoned());
  assert(close_calls == 2);

  const std::string open_err = ExpectRuntimeError([&] { session.Open(3, MakeRequest(9), /*deferred=*/true); });
  assert(open_err.find("uncertain") != std::string::npos);
}
}  // namespace

int main() {
  TestUnknownIdDoesNotPoison();
  TestReleaseSlotThrowPoisonsSession();
  TestSpecCloseThrowPoisonsSession();
  std::puts("batch_session_close_test: ok");
  return 0;
}
