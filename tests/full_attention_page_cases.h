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
