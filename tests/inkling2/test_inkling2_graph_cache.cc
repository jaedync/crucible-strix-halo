// CPU test for the bounded forward graph cache (key match, LRU order,
// eviction, single destroy of each handle, duplicate rejection).
#include "../../engine/model/inkling2/forward_graph_cache.h"
#include "../../engine/model/inkling2/head_policy.h"
#include "../../engine/runtime/sampling.h"

#include <cassert>
#include <cstdio>
#include <map>
#include <stdexcept>

using namespace crucible::inkling2;

static ForwardGraphKey Key(int n, uintptr_t h_cur = 0x1000) {
  ForwardGraphKey k;
  k.n_tokens = n;
  k.weights = 0x10;
  k.kv_base = 0x2000;
  k.conv_base = 0x3000;
  k.max_ctx = 64;
  k.ws_base = 0x4000;
  k.ws_max_tokens = 8;
  k.ws_max_logit_rows = 8;
  k.h_cur = h_cur;
  k.h_next = h_cur + 0x100;
  k.pos_dev = 0x5000;
  return k;
}

static void TestScreenModes() {
  using M = ForwardLogitsMode;
  crucible::sampling::Options opts;
  assert(DecodeHeadMode(opts, 1, true) == M::kScreenGreedy);
  assert(DecodeHeadMode(opts, 1, false) == M::kAllRows);
  assert(DecodeHeadMode(opts, 17, true) == M::kAllRows);
  opts.presence_penalty = 1;
  assert(DecodeHeadMode(opts, 1, true) == M::kAllRows);
  opts.presence_penalty = 0;
  opts.temperature = 1;
  assert(DecodeHeadMode(opts, 1, true) == M::kAllRows);
  opts.top_p = 0.95;
  assert(DecodeHeadMode(opts, 1, true) == M::kAllRows);
  for (int k = 1; k <= 20; ++k) {
    opts.top_k = k;
    assert(DecodeHeadMode(opts, 1, true) == M::kScreenSampled);
    assert(DecodeHeadMode(opts, 1, false) == M::kAllRows);
  }
  assert(ScreenBlocks(DecodeHeadMode(opts, 1, true)) == 64);
  auto full = [&](auto field, auto value) {
    auto other = opts;
    other.*field = value;
    assert(DecodeHeadMode(other, 1, true) == M::kAllRows);
  };
  using Options = crucible::sampling::Options;
  full(&Options::top_p, 1.0);
  full(&Options::top_p, 0.96);
  full(&Options::top_k, 21);
  full(&Options::top_k, 64);
  full(&Options::min_p, 0.1);
  full(&Options::repetition_penalty, 1.1);
  full(&Options::frequency_penalty, 0.1);
  full(&Options::temperature, 1.1);
}

int main() {
  TestScreenModes();
  std::map<int, int> destroyed;
  {
    BoundedGraphCache<int, int> cache(3, [&](int h) { ++destroyed[h]; });
    for (int n = 1; n <= 3; ++n) cache.Insert(Key(n), 100 + n, n);
    assert(cache.size() == 3 && cache.stats().captures == 3);
    // Each field that a graph bakes in must split the key.
    auto changed = [&](auto mutate) {
      ForwardGraphKey k = Key(1);
      mutate(k);
      return cache.Find(k) == nullptr;
    };
    assert(changed([](ForwardGraphKey& k) { k.kv_base += 4; }));
    assert(changed([](ForwardGraphKey& k) { k.page_table = 0x2500; }));
    assert(changed([](ForwardGraphKey& k) { k.logits_mode = int(ForwardLogitsMode::kScreenGreedy); }));
    assert(changed([](ForwardGraphKey& k) { k.logits_mode = int(ForwardLogitsMode::kScreenSampled); }));
    assert(changed([](ForwardGraphKey& k) { k.kv_splits = 64; }));
    assert(changed([](ForwardGraphKey& k) { k.route.top_k = 16; }));
    assert(changed([](ForwardGraphKey& k) { k.route.alpha_norm = true; }));
    assert(changed([](ForwardGraphKey& k) { k.screen = 0x3200; }));
    for (size_t i = 0; i < kMaxGraphForwardTokens; ++i) {
      assert(changed([i](ForwardGraphKey& k) { k.slot_ctx[i] = 128; }));
      assert(changed([i](ForwardGraphKey& k) { k.slot_splits[i] = 2; }));
      assert(changed([i](ForwardGraphKey& k) { k.slot_kv[i] = 0x3000; }));
      assert(changed([i](ForwardGraphKey& k) { k.slot_page_table[i] = 0x3500; }));
      assert(changed([i](ForwardGraphKey& k) { k.slot_conv[i] = 0x4000; }));
    }
    assert(changed([](ForwardGraphKey& k) { k.conv_base += 4; }));
    assert(changed([](ForwardGraphKey& k) { k.ws_base += 4; }));
    assert(changed([](ForwardGraphKey& k) { k.h_cur = 0x9000; }));
    assert(changed([](ForwardGraphKey& k) { k.verify_conv = 0x7000; }));
    assert(changed([](ForwardGraphKey& k) { k.verify_swa = 0x7000; }));
    assert(changed([](ForwardGraphKey& k) { k.taps = 0x7000; }));
    assert(changed([](ForwardGraphKey& k) { k.draft_rows = 0x7000; }));
    assert(changed([](ForwardGraphKey& k) { k.draft_num_taps = 4; }));
    assert(changed([](ForwardGraphKey& k) { k.draft_tap_ids[0] = 5; }));
    assert(changed([](ForwardGraphKey& k) { k.verify_rows = 8; }));
    assert(changed([](ForwardGraphKey& k) { k.max_ctx = 65; }));
    assert(changed([](ForwardGraphKey& k) { k.logits_mode = 1; }));
    assert(changed([](ForwardGraphKey& k) { k.bf16_act = true; }));
    assert(changed([](ForwardGraphKey& k) { k.kv_elem_bytes = 2; }));
    assert(changed([](ForwardGraphKey& k) { k.numerics_exact = true; }));
    assert(changed([](ForwardGraphKey& k) { k.pos_dev = 0x5004; }));
    assert(changed([](ForwardGraphKey& k) { k.lookahead_progress = 0x5100; }));
    assert(changed([](ForwardGraphKey& k) { k.ablate = 0x6000; }));
    assert(changed([](ForwardGraphKey& k) { k.ablate_stock_mask = 1ull; }));
    assert(cache.stats().replays == 0);
    // Touch 1, so 2 is the least recently used entry.
    auto* e1 = cache.Find(Key(1));
    assert(e1 && e1->handle == 101 && e1->extra == 1 && cache.stats().replays == 1);
    cache.Insert(Key(4), 104, 4);
    assert(cache.size() == 3 && cache.stats().evictions == 1);
    assert(destroyed[102] == 1 && !cache.Find(Key(2)));
    assert(cache.Find(Key(1)) && cache.Find(Key(3)) && cache.Find(Key(4)));
    // A duplicate insert destroys the new handle and keeps the old one.
    bool threw = false;
    try {
      cache.Insert(Key(4), 204, 4);
    } catch (const std::logic_error&) {
      threw = true;
    }
    assert(threw && destroyed[204] == 1 && cache.Find(Key(4))->handle == 104);
    // Parity is part of the key: same shape, other h_cur start.
    cache.Insert(Key(1, 0x1100), 111, 5);
    assert(cache.size() == 3 && cache.Find(Key(1, 0x1100))->handle == 111);
  }
  // Destruction releases each live handle exactly once.
  for (const auto& [h, n] : destroyed) assert(n == 1);
  assert(destroyed.size() == 6);  // 102, 204, then eviction of one, then the 3 live handles.
  bool threw = false;
  try {
    BoundedGraphCache<int, int> bad(0, [](int) {});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  assert(threw);
  std::puts("PASS: inkling2 forward graph cache");
  return 0;
}
