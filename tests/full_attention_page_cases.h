// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../engine/ffi/full_kv_pool.h"
#include "../engine/model/inkling2/state.h"
#include "../engine/model/muse_glimmer/state.h"

#include <array>
#include <cassert>
#include <vector>

inline void CheckDraftAdmission() {
  using namespace crucible::ffi;
  struct Limited : FullKvMemory {
    size_t available = SIZE_MAX;
    bool HasRoom(size_t n, uint64_t) const override { return n <= available; }
  };
  auto memory = std::make_unique<Limited>();
  auto& limit = memory->available;
  constexpr FullKvLayout shape{"tiny", 2, 2, 16, 4, 32, 0};
  FullKvPool pool(shape, SessionConfig{}, "tiny", std::move(memory));
  constexpr size_t draft = 4096;
  limit = shape.FixedBytes(128) + 3 * sizeof(uint8_t*) + draft;
  pool.CheckLane(128, draft);
  --limit;
  bool refused = false;
  try {
    pool.CheckLane(128, draft);
  } catch (const Failure& e) {
    refused = e.Status() == CRUCIBLE_E_REFUSED && std::string_view(e.what()).starts_with("kv_pool_busy");
  }
  assert(refused);
  pool.CheckLane(128, 0);
  assert(!pool.Pool().ActiveSequenceCount());
}

inline void CheckReserveEviction() {
  using namespace crucible::ffi;
  using crucible::StateTenant;
  struct HostMem : FullKvMemory {
    uint64_t available = 1ULL << 30;
    mutable int sample_calls = 0;
    std::optional<uint64_t> AvailableHostBytes() const override {
      ++sample_calls;
      return available;
    }
  };
  auto memory = std::make_unique<HostMem>();
  auto& avail = memory->available;
  auto& sample_calls = memory->sample_calls;
  constexpr FullKvLayout shape{"tiny", 4, 2, 16, 4, 32, 0};
  SessionConfig sc;
  sc.slots = 2;
  sc.kv_pages_per_segment = 4;
  sc.kv_min_segments = 1;
  sc.kv_max_segments = 2;
  sc.cache_mib = 1;
  sc.host_reserve_mib = 1;
  FullKvPool pool(shape, sc, "tiny", std::move(memory));

  struct FakePlanes {
    std::vector<uint8_t> ring;
    int draft_rows = 0;
    std::vector<uint8_t> draft_buf{};
    std::vector<KvPlanes> operator()(size_t n) const {
      const size_t bytes = std::min<size_t>(n, 32) * 4 * 16;
      return {KvPlanes{const_cast<uint8_t*>(ring.data()), bytes, bytes, 1}};
    }
    int DraftRows() const { return draft_rows; }
    std::vector<KvPlanes> Draft(size_t, int rows, bool) const {
      if (rows <= 0 || draft_buf.empty()) return {};
      return {KvPlanes{const_cast<uint8_t*>(draft_buf.data()), draft_buf.size(), draft_buf.size(), 1}};
    }
  };
  FakePlanes planes{std::vector<uint8_t>(32 * 4 * 16, 0x5a)};

  auto make_keys = [](size_t n, int seed) {
    std::vector<int> k(n);
    for (size_t i = 0; i < n; ++i) k[i] = int((i + seed) % 97);
    return k;
  };
  auto save_turn = [&](uint64_t id, uint64_t seq, StateTenant tenant, const std::vector<int>& keys,
                       bool refresh = false) {
    OpenRequest req;
    req.ids = keys;
    req.tenant = tenant;
    FullKvLease lease;
    std::vector<uint8_t*> table(4, nullptr);
    pool.Open(lease, id, seq, req, keys, tenant, table.data(), 128, planes);
    pool.Written(lease, seq, keys.size());
    pool.Save(seq, lease, keys, refresh, planes);
    pool.ReleaseSequence(lease.slot, seq, lease.cache);
  };

  StateTenant ta{};
  ta[0] = 1;
  StateTenant tb{};
  tb[0] = 2;
  const auto k1 = make_keys(32, 3);
  const auto k2 = make_keys(64, 19);
  save_turn(1, 1, ta, k1);
  save_turn(2, 2, tb, k2);
  const size_t two_entries = pool.Checkpoints().TotalBytes();
  assert(two_entries > 0 && pool.Checkpoints().OffGrid().size() == 1 && pool.Checkpoints().GridCount() == 1);

  // Tighten available host memory below reserve + charge, while evicting stored checkpoints restores room.
  // Verify AvailableHostBytes() is sampled once per Save so OS frees cannot be double-counted during eviction.
  const size_t charge_k3 = sizeof(FullKvTail) + shape.FixedBytes(35) + shape.PageBytes(35) + 35 * sizeof(int);
  const uint64_t reserve = uint64_t(sc.host_reserve_mib) << 20;
  avail = reserve + charge_k3 / 2;
  sample_calls = 0;
  auto k3 = k1;
  k3.push_back(7);
  k3.push_back(8);
  k3.push_back(9);
  save_turn(3, 3, ta, k3);
  assert(sample_calls == 1);
  bool found_k3 = false;
  for (const auto& entry : pool.Checkpoints().OffGrid()) {
    if (entry.tokens == 35 && entry.tenant == ta) found_k3 = true;
  }
  assert(found_k3);

  // Refreshing an existing grid checkpoint under tight reserve credits the replaced grid payload.
  avail = reserve + shape.FixedBytes(64) + 1024;
  save_turn(4, 4, tb, k2);
  assert(pool.Checkpoints().GridCount() == 1 && pool.Checkpoints().OffGridCount() == 1);
  const uint64_t epoch_before = pool.Epoch();
  avail = reserve;
  sample_calls = 0;
  save_turn(5, 5, tb, k2, true);
  assert(sample_calls == 1 && pool.Epoch() == epoch_before + 1 &&
         pool.Checkpoints().GridCount() == 1 && pool.Checkpoints().OffGridCount() == 1);

  // A non-refresh draft upgrade that cannot fit must keep the existing off-grid entry and its draft rows.
  avail = 1ULL << 30;
  planes.draft_rows = 2;
  planes.draft_buf.assign(256, 0x3c);
  save_turn(6, 6, ta, k3);
  assert(pool.Checkpoints().OffGrid().front().draft_rows == 2);
  planes.draft_rows = 4;
  planes.draft_buf.assign(2ULL << 20, 0x4d);  // exceeds 1 MiB budget
  const size_t before_upgrade_fail = pool.Checkpoints().TotalBytes();
  save_turn(7, 7, ta, k3);
  assert(pool.Checkpoints().OffGrid().front().draft_rows == 2 &&
         pool.Checkpoints().TotalBytes() == before_upgrade_fail);
  planes.draft_rows = 0;
  planes.draft_buf.clear();

  // When even evicting every stored checkpoint cannot meet reserve + charge, refuse without evicting anything.
  const size_t before_refusal = pool.Checkpoints().TotalBytes();
  assert(before_refusal > 0);
  avail = reserve > before_refusal ? reserve - before_refusal : 0;
  StateTenant tc{};
  tc[0] = 3;
  save_turn(8, 8, tc, make_keys(40, 41));
  assert(pool.Checkpoints().TotalBytes() == before_refusal);
  pool.Pool().CheckInvariants();
}

inline void CheckFullPageViews() {
  // The two logical pages are deliberately in reverse address order.
  auto ink = crucible::inkling2::kInkling2Tiny;
  auto muse = crucible::muse_glimmer::kMuseGlimmerTiny;
  ink.max_context = muse.max_context = 128;
  crucible::inkling2::Inkling2State a(ink, 128, true);
  crucible::muse_glimmer::MuseGlimmerCpuState b(muse, 128, true);
  assert(b.full_k.empty() && b.full_v.empty());
  const auto check = [](auto& state, int visits, int dim, auto row) {
    std::vector<float> backing(size_t(2 * visits * 2 * 64 * dim));
    auto base = [&](int page) { return backing.data() + (1 - page) * visits * 2 * 64 * dim; };
    for (int i : {0, 1}) state.page_table[i] = reinterpret_cast<uint8_t*>(base(i));
    for (int t : {0, 63, 64, 127}) {
      for (int plane = 0; plane < visits * 2; ++plane) {
        assert(row(plane, t) == base(t / 64) + (plane * 64 + t % 64) * dim);
      }
    }
  };
  std::vector<int> full;
  for (const auto& app : ink.BuildSchedule()) {
    if (!app.is_full) continue;
    const auto& slot = a.kv.at(app.cache_slot);
    assert(slot.k.empty() && slot.v.empty());
    full.push_back(app.cache_slot);
  }
  check(a, ink.TotalFullApps(), ink.kv_heads * ink.head_dim, [&](int plane, int t) {
    const auto& slot = a.kv.at(full.at(plane / 2));
    return plane % 2 ? slot.ValAt(t) : slot.KeyAt(t);
  });
  full.clear();
  for (int l = 0; l < muse.layers; ++l) if (muse.IsFullAttn(l)) full.push_back(l);
  check(b, muse.TotalFullLayers(), muse.KvDim(), [&](int plane, int t) {
    const int layer = full.at(plane / 2);
    return plane % 2 ? b.ValRow(layer, t) : b.KeyRow(layer, t);
  });
}
