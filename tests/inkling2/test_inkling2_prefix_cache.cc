// Host tests for the Inkling 2 multi-turn prefix cache: turn-end and prefill-end snapshots, exact-length restore,
// eviction, stops, closes, cache controls, routes and drafts.
#include "../../engine/ffi/inkling2_backend.h"
#include "prefix_cache_suite.h"

#include <unistd.h>

using namespace inkling2_test;
namespace host = crucible::ffi::inkling2;

// A NaN at any place in a row must reach the checks.
static void TestMaxAbsDiff() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> good = {1, 2, 3};
  for (size_t i = 0; i < good.size(); ++i) {
    auto bad = good;
    bad[i] = nan;
    CHECK(std::isnan(MaxAbsDiff(bad, good)) && std::isnan(MaxAbsDiff(good, bad)));
  }
  CHECK(std::isnan(Worse(0, nan)) && std::isnan(Worse(nan, 1)) && Worse(1, 2) == 2 && Worse(2, 1) == 2);
  CHECK(MaxAbsDiff(good, good) == 0 && MaxAbsDiff(good, {1, 4, 2.5f}) == 2);
  CHECK(std::isinf(MaxAbsDiff(good, {1, 2})) && std::isinf(MaxAbsDiff({}, {})));
}

// Entry sizes, order of eviction, refresh and draft upgrades of the container alone.
static void TestContainer() {
  using Cache = Inkling2PrefixCache<int>;
  const auto rows = [](std::vector<int> tokens, int top_k = 4) {
    std::vector<Inkling2CacheRow> out;
    for (const int token : tokens) out.push_back({token, {top_k, false}});
    return out;
  };
  const Cache::Tenant a{1}, b{2};
  const auto keep = [](int value) { return [value] { return std::optional(value); }; };
  const auto found = [](const int* hit) { return hit ? *hit : -1; };
  const size_t entry = Cache::EntryBytes(100, 2);

  Cache off(0);
  bool made = false;
  CHECK(!off.Put(a, rows({1, 2}), 1, 0, false, [&] { made = true; return std::optional(1); }));
  CHECK(!made && off.Size() == 0 && off.UsedBytes() == 0);

  Cache cache(3 * entry);
  CHECK(cache.Put(a, rows({1, 2}), 100, 0, false, keep(10)));
  CHECK(cache.Put(b, rows({1, 2}), 100, 0, false, keep(20)));
  CHECK(cache.Put(a, rows({1, 2}, 6), 100, 0, false, keep(30)));
  CHECK(cache.Size() == 3 && cache.UsedBytes() == cache.MaxBytes());
  CHECK(found(cache.Find(a, rows({1, 2, 3}, 6))) == 30);
  CHECK(found(cache.Find(b, rows({1, 2, 3}))) == 20);
  CHECK(found(cache.Find(a, rows({1, 2, 3}))) == 10);
  CHECK(found(cache.Find(a, rows({1, 2}))) == -1);     // The prompt needs a row of its own.
  CHECK(found(cache.Find(a, rows({1, 3, 2}))) == -1);  // A part of a snapshot is never used.

  // The newest are a, b and then a with route 6, which goes first.
  CHECK(cache.Put(b, rows({7, 8}), 100, 0, false, keep(40)));
  CHECK(cache.Size() == 3 && cache.UsedBytes() == cache.MaxBytes());
  CHECK(!cache.Find(a, rows({1, 2, 3}, 6)) && cache.Find(b, rows({1, 2, 3})));

  // An equal entry stays until a refresh or more draft rows replace it.
  CHECK(!cache.Put(a, rows({1, 2}), 100, 0, false, keep(11)) && found(cache.Find(a, rows({1, 2, 3}))) == 10);
  CHECK(cache.Put(a, rows({1, 2}), 100, 2, false, keep(12)) && found(cache.Find(a, rows({1, 2, 3}))) == 12);
  CHECK(!cache.Put(a, rows({1, 2}), 100, 1, false, keep(13)) && found(cache.Find(a, rows({1, 2, 3}))) == 12);
  CHECK(cache.Put(a, rows({1, 2}), 100, 0, true, keep(14)) && found(cache.Find(a, rows({1, 2, 3}))) == 14);
  CHECK(cache.Size() == 3 && cache.UsedBytes() == cache.MaxBytes());

  // A snapshot above the budget evicts nothing. A failed allocation stores nothing.
  CHECK(!cache.Put(a, rows({5}), 4 * entry, 0, false, keep(50)) && cache.Size() == 3);
  CHECK(!cache.Put(a, rows({5}), 100, 0, false, [] { return std::optional<int>(); }));
  CHECK(cache.UsedBytes() == cache.Size() * entry && !cache.Find(a, rows({5, 6})));

  // A refresh never leaves the old entry, also when the new snapshot does not fit.
  CHECK(cache.Find(a, rows({1, 2, 3})) && !cache.Put(a, rows({1, 2}), 4 * entry, 0, true, keep(15)));
  CHECK(!cache.Find(a, rows({1, 2, 3})) && cache.UsedBytes() == cache.Size() * entry);
}

// A stock and an ablated request of one tenant never share a snapshot.
static void TestAblatedTenant() {
  host::Inkling2SessionCache<int> cache(1);
  OpenRequest open;
  open.ids = {3, 5, 7};
  const auto request = [&](uint64_t id, bool ablate) {
    open.ablate = ablate;
    return host::Inkling2HostRequest(id, id, open, kInkling2Tiny, 16, nullptr);
  };
  const auto hit = [&](uint64_t id, bool ablate) {
    auto r = request(id, ablate);
    int found = -1;
    cache.TryRestore(r, [&](int value) {
      found = value;
      r.state.pos = 2;
    });
    return found;
  };
  for (const bool ablate : {false, true}) {
    auto r = request(1 + ablate, ablate);
    cache.TryRestore(r, [](int) {});
    r.AppendRows(std::vector<int>{3, 5});
    r.state.pos = 2;
    CHECK(!cache.Wants(r));  // A prefill that did not end has no snapshot.
    r.prefilled = true;
    CHECK(cache.Wants(r));
    if (ablate) CHECK(hit(9, true) == -1);
    cache.Capture(r, 8, 0, [&] { return std::optional(int(ablate)); });
    CHECK(!cache.Wants(r));
  }
  CHECK(hit(3, false) == 0 && hit(4, true) == 1);
}

// The session tells the cache where the reply starts. A client that drops the reply finds its last prompt, next to an idle
// conversation, in a budget of three snapshots.
static void TestReplyNotSentBack() {
  host::Inkling2SessionCache<int> cache(1);
  const auto turn = [&](uint64_t id, std::vector<int> ids) {
    OpenRequest open;
    open.ids = std::move(ids);
    auto r = host::Inkling2HostRequest(id, id, open, kInkling2Tiny, 64, nullptr);
    const size_t restored = cache.TryRestore(r, [&](int rows) { r.state.pos = rows; });
    const auto save = [&](std::vector<int> tokens) {
      r.AppendRows(tokens);
      r.state.pos += int(tokens.size());
      CHECK(cache.Wants(r));
      cache.Capture(r, 300 << 10, 0, [&] { return std::optional(r.state.pos); });
    };
    r.prefilled = true;
    save({open.ids.begin() + r.state.pos, open.ids.end()});
    save({90, 91});
    return restored;
  };
  CHECK(turn(1, {7, 8, 9}) == 0);
  std::vector<int> ids = {3, 5};
  for (uint64_t id = 2; id < 12; ++id) {
    const size_t last = ids.size() - 2;
    CHECK(turn(id, ids) == last);
    ids.insert(ids.end(), {10, int(id)});
  }
  CHECK(turn(12, {7, 8, 9, 4}) == 3);
}

// A pass that throws leaves half-written rows. Its request never reaches the cache, and older entries stay.
static void TestPoisonedSession(const std::string& checkpoint) {
  st::Checkpoint ck(checkpoint);
  auto weights = LoadDenseWeights(ck, kInkling2Tiny);
  std::vector<float> logits;
  host::Inkling2HostSession session(weights, 2, 32, &logits, nullptr, /*cache_mib=*/8);
  OpenRequest open;
  open.ids = {3, 5, 7};
  open.max_tokens = 8;
  open.default_stop = false;
  session.Open(1, open);
  session.Prefill(1, {}, 0, {});
  session.Step({1});
  const size_t stored = session.CacheBytes();
  CHECK(stored > 0);
  const int hidden = weights.geom.hidden;
  weights.geom.hidden = 0;  // The next forward throws.
  bool threw = false;
  try {
    session.Step({1});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  weights.geom.hidden = hidden;
  CHECK(threw && session.Poisoned());
  session.Close(1);
  CHECK(session.CacheBytes() == stored);
}

int main() {
  TestMaxAbsDiff();
  TestContainer();
  TestAblatedTenant();
  TestReplyNotSentBack();
  const fs::path tmp = fs::temp_directory_path() / ("inkling2_prefix_cache_" + std::to_string(::getpid()));
  WriteSyntheticTinyCheckpoint(tmp / "plain");
  TestPoisonedSession((tmp / "plain").string());
  WriteSyntheticTinyCheckpoint(tmp / "mtp");
  WriteSyntheticTinyMtpSidecar(tmp / "mtp");
  const auto make = [](const LoadConfig& load, const std::string&, bool) -> std::unique_ptr<EngineBackend> {
    return std::make_unique<crucible::ffi::inkling2::Inkling2HostEngine>(load);
  };
  RunSuite({.tag = "HOST-AR", .checkpoint = (tmp / "plain").string(), .make = make});
  RunSuite({.tag = "HOST-MTP", .checkpoint = (tmp / "mtp").string(), .draft = Draft::kMtp, .spec = 3, .make = make});
  fs::remove_all(tmp);
  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED: %d assertions\n", g_failures);
    return 1;
  }
  std::printf("PASS: test_inkling2_prefix_cache\n");
  return 0;
}
