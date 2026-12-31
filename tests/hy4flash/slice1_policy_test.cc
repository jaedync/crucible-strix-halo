#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
#include <numeric>
#include <random>

#include "../../engine/model/hy4flash/arena_plan.h"
#include "../../engine/model/hy4flash/gpu_slice1_kernels.h"
#include "../../engine/model/hy4flash/latent_moe.h"
#include "../../engine/model/hy4flash/mrope.h"

namespace {
using namespace crucible::hy4flash;

void ProjectionPolicy() {
  // A partial tile must cover every live row with the smallest register group.
  for (int rows = 1; rows <= kVerifyRows; ++rows) {
    const int width = Hy4GemvRows(rows);
    assert(width == 1 || width == 2 || width == 4 || width == 8);
    assert(width >= rows && width / 2 < rows);
  }
  for (int k = 3; k <= 8; ++k) {
    for (int out : {1, 128, 576, 4304, kVocab}) {
      const auto w = Hy4Exl3Shape(kHidden, out, k);
      assert(w.logical_out == out && w.out_dim == (out + 127) / 128 * 128);
      assert(w.exl3_k == k && w.front_s == (out == kVocab));
      for (int rows : {1, 4, 8, 16, 64, 1024, 4096}) {
        const uint64_t one = uint64_t(rows) * w.out_dim * sizeof(float);
        assert(Hy4LinearSplits(w, rows, one, false) == 1);
        assert(Hy4LinearSplits(w, rows, 32 * one, true) == 1);
        for (int n = 1; n <= 16; ++n) {
          const int s = Hy4LinearSplits(w, rows, n * one, false);
          assert(s >= 1 && s <= n && (w.in_dim / 16) % s == 0);
        }
      }
    }
  }
  const auto down = Hy4Exl3Shape(kDenseInter, kHidden, 5);
  constexpr uint64_t plane = (kHidden + 64) * 64 * sizeof(float);
  assert(Hy4LinearSplits(down, 64, 4 * plane - 1, false) == 1);
  assert(Hy4LinearSplits(down, 64, 4 * plane, false) == 4);
  assert(Hy4LinearSplits(down, 64, 4 * plane, true) == 1);
  for (const auto& invalid : {Hy4DeviceLinear{kHidden, 64, 64, 6}, Hy4DeviceLinear{129, 128, 128, 8},
                              Hy4DeviceLinear{kHidden, 16, 16, 0}}) {
    assert(!Hy4CanPairDecode(invalid, 1 << 20, 1 << 20));
    assert(!Hy4CanWideDecode(invalid, kHy4SuperGemv, 1 << 20, 1 << 20));
  }
  // Production dense matrix head_weight_projection.weight has out_dim=16, exl3_k=0: must never divide by zero.
  for (int out_small : {1, 16, 64, 127}) {
    const Hy4DeviceLinear dense_small{kHidden, out_small, out_small, 0};
    assert(Hy4LinearSplits(dense_small, kVerifyRows, 1ull << 20, false) == 1);
    assert(Hy4LinearSplits(dense_small, 1, 1ull << 20, false) == 1);
    assert(!Hy4CanWideDecode(dense_small, kHy4SuperGemv, 1ull << 20, 1ull << 20));
  }
  for (int k : {5, 6, 8}) {
    const auto w = Hy4Exl3Shape(kHidden, kHidden, k);
    const int splits = Hy4LinearSplits(w, kVerifyRows, 1ull << 30, false);
    const uint64_t in32 = uint64_t(kHy4SuperGemv) * w.in_dim * sizeof(uint16_t);
    const uint64_t out32 = uint64_t(kHy4SuperGemv) * w.out_dim * splits * sizeof(float);
    assert(Hy4CanWideDecode(w, kHy4SuperGemv, in32, out32));
    assert(!Hy4CanWideDecode(w, kHy4SuperGemv, in32 - 1, out32));
    assert(!Hy4CanWideDecode(w, kHy4SuperGemv, in32, out32 - 1));
  }
  // The two groups must use the original eight-row split count. A single
  // plane for sixteen rows can fit fewer splits and change the reduction.
  for (int k : {6, 8}) {
    const auto w = Hy4Exl3Shape(kHidden, kKvLora + kRope, k);
    const int splits = Hy4LinearSplits(w, kVerifyRows, 1ull << 30, false);
    const uint64_t input = 16 * w.in_dim * sizeof(uint16_t);
    const uint64_t output = 16 * w.out_dim * splits * sizeof(float);
    assert(splits > 1 && Hy4CanPairDecode(w, input, output));
    assert(!Hy4CanPairDecode(w, input - 1, output));
    assert(!Hy4CanPairDecode(w, input, output - 1));
    assert(!Hy4CanPairDecode(Hy4Exl3Shape(kHidden, kVocab, k), input, 1ull << 30));
  }
  // In this tight arena a single tail row fits five splits but eight
  // rows fit only two. A merged launch must not change the tail sum.
  const auto uneven = Hy4Exl3Shape(1280, 128, 6);
  constexpr uint64_t budget = 16 * 2 * 128 * sizeof(float);
  assert(Hy4LinearSplits(uneven, 8, budget, false) == 2);
  assert(Hy4LinearSplits(uneven, 1, budget, false) == 5);
  assert(!Hy4CanPairDecode(uneven, 1 << 20, budget));
  assert(PlanPrefill(63, 512, false, false).ihc_splits == 4);
  assert(PlanPrefill(64, 2048, true, false).expanded_flash);
  assert(!PlanPrefill(64, 2049, true, false).expanded_flash);
  assert(!PlanPrefill(64, 2048, true, true).expanded_flash);
  assert(PlanPrefill(1024, kMaxContext, true, false).route_height == 128);
  assert(PlanPrefill(kHy4FlashMinRows, kMaxContext, true, false).route_height == 128);
  assert(PlanPrefill(kHy4FlashMinRows - 1, kMaxContext, true, false).route_height == kVerifyRows);
}

void SwaSlabLimits() {
  for (int rows = 1; rows <= kMaxPrefillRows; ++rows) {
    const int keys = Hy4SwaTailKeys(rows);
    if (rows <= kIdxTokens - kSwaWindow) {
      assert(!keys);
      continue;
    }
    // The last 16-query tile consumes complete 32-key fragments, even
    // with a single live row and a masked final fragment.
    const int tail = rows - kSwaWindow;
    const int last = (tail - 1) / 16 * 16;
    assert(keys % 64 == 0 && keys >= last + kSwaWindow + 32);
    assert(keys - 64 < last + kSwaWindow + 32);
    const auto w = arena_detail::Workspace(rows, 1, false, false);
    assert(uint64_t(keys / 16) * 8 * (16 * (kQkHead + kVHead) + 16) * 2 <= w.absorbed.bytes);
  }
}

void ResidentInput() {
  auto w = Hy4Exl3Shape(kLatentMoe, kMoeInter, 4);
  assert(Hy4ResidentExpert(w, 0));
  assert(!Hy4ResidentExpert(w, 8));
  // A fixed 1536-wide weight strip would overread the last tile by 1 KiB.
  w.in_dim -= 128;
  assert(!Hy4ResidentExpert(w, 0));
  w.in_dim = kLatentMoe;
  w.out_dim -= 128;
  assert(!Hy4ResidentExpert(w, 0));
  for (int chunks = 1; chunks <= 64; ++chunks) {
    const int width = chunks * 128;
    for (int splits : {1, 2, 3, 4}) {
      if (chunks % splits) continue;
      const int span = chunks / splits;
      assert(Hy4CacheInput(width, splits, 0) == (span <= 32 && span % 2 == 0));
      assert(!Hy4CacheInput(width, splits, 8));
    }
  }
}

void StagedPrefill() {
  for (int width = 3; width <= 8; ++width) {
    auto w = Hy4Exl3Shape(8192, kHidden, width);
    assert(!Hy4StagePrefill(w, 127, 4));
    assert(Hy4StagePrefill(w, 128, 4) == (width == 6 || width == 8));
    assert(!Hy4StagePrefill(w, 4096, 1));
    w.front_s = 1;
    assert(!Hy4StagePrefill(w, 4096, 1));
    assert(!Hy4StagePrefill(w, 4096, 4));
  }
}

void ScratchPitch() {
  for (int rows : {1, 8, 16, 128, 4096}) {
    const auto plan = arena_detail::Workspace(rows, 1, false, false);
    for (int width : {128, 640, 1024, 1536, 3072, 8192, 16384}) {
      const uint64_t x = uint64_t(rows) * width * 2, y = 2 * x;
      assert(Hy4ScratchPitch(width, rows, 2, x) == width);
      assert(Hy4ScratchPitch(width, rows, 4, y) == width);
      for (auto bytes : {2, 4}) {
        const auto cap = bytes == 2 ? plan.linear_in.bytes : plan.linear_partial.bytes;
        const auto pitch = Hy4ScratchPitch(width, rows, bytes, cap);
        assert(uint64_t(pitch) * rows * bytes <= cap);
        assert(pitch * bytes == width * bytes + (width * bytes % 4096 ? 0 : 256));
      }
    }
  }
}

void RotaryAndGraph() {
  std::array<int, 3> count{};
  for (int pair = 0; pair < 32; ++pair) {
    const int axis = Hy4RopePlane(pair);
    assert(axis == (pair >= 30 ? 0 : pair % 3));
    ++count.at(axis);
  }
  assert((count == std::array{12, 10, 10}));
  int pos = 0;
  Hy4DecodeGraphKey key{1, 2, 3, 4, &pos};
  const auto change = [&](auto member, auto value) {
    auto next = key;
    next.*member = value;
    assert(next != key);
  };
  using K = Hy4DecodeGraphKey;
  change(&K::allocation_id, 2);
  change(&K::workspace_id, 3);
  change(&K::rollback_id, 4);
  change(&K::weights_id, 5);
  change(&K::pos_dev, nullptr);
  change(&K::kv_tier, Hy4KvTier::kFp8Latent);
  change(&K::index_limit, 512);
  change(&K::rows, 8);
  change(&K::screen_blocks, 32);
  for (auto field : {&K::exact_mode, &K::mrope, &K::compact_index, &K::full_logits, &K::verify})
    change(field, true);
  const auto old = key;
  ++pos;
  assert(key == old);
}

void ExpertWidths() {
  const auto k4 = Hy4Exl3Shape(kLatentMoe, kMoeInter, 4);
  auto k5 = k4;
  k5.exl3_k = 5;
  std::array<Hy4DeviceMlp, kExperts> bank;
  bank.fill({k4, k4, k5});
  assert(Hy4UniformExpertK(bank, &Hy4DeviceMlp::gate) == 4);
  assert(Hy4UniformExpertK(bank, &Hy4DeviceMlp::down) == 5);
  bank.back().gate = k5;
  bank[0].down.front_s = 1;
  assert(Hy4UniformExpertK(bank, &Hy4DeviceMlp::gate) == 0);
  assert(Hy4UniformExpertK(bank, &Hy4DeviceMlp::up) == 4);
  assert(Hy4UniformExpertK(bank, &Hy4DeviceMlp::down) == 0);
  bank[0].down.front_s = 0;
  for (auto& e : bank) e.down.exl3_k = 6;
  assert(Hy4UniformExpertK(bank, &Hy4DeviceMlp::down) == 0);
  const auto k3 = Hy4Exl3Shape(kLatentMoe, kMoeInter, 3);
  const auto k35 = Hy4Exl3Shape(kLatentMoe, kMoeInter, 35);
  bank.fill({k3, k3, k35});
  assert(Hy4UniformExpertK(bank, &Hy4DeviceMlp::gate) == 3);
  assert(Hy4UniformExpertK(bank, &Hy4DeviceMlp::up) == 3);
  assert(Hy4UniformExpertK(bank, &Hy4DeviceMlp::down) == 35);
  bank.back().down = k3;
  assert(Hy4UniformExpertK(bank, &Hy4DeviceMlp::down) == 0);
}

void RouteOrder() {
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  constexpr float inf = std::numeric_limits<float>::infinity();
  assert(std::isnan(Hy4ClampGate(nan)) && std::isnan(Hy4ClampUp(nan)));
  assert(Hy4ClampGate(-20.f) == -20.f && Hy4ClampGate(inf) == 10.f);
  assert(Hy4ClampUp(-inf) == -10.f && Hy4ClampUp(inf) == 10.f);
  for (int rows : {64, 65, 128, 1024, 4096}) {
    const int routes = rows * kTopK;
    const auto layout = arena_detail::Workspace(rows, 1, false, false);
    const int pitch = Hy4ScratchPitch(routes, kLatentMoe / 16, 32, layout.moe_down.bytes);
    assert((pitch * 32) % 4096 != 0 && pitch >= routes);
    assert(uint64_t(pitch) * kLatentMoe * 2 <= layout.moe_down.bytes);
  }
  constexpr std::array choices{nan, nan, -inf, -0.f, 0.f, 0.125f, 1.f, inf};
  std::mt19937 gen(417);
  // Zero marks an expert that was already selected. Even NaNs must beat it.
  for (auto value : choices) assert(Hy4RouteKey(value) > 0);
  Vec scores(kExperts, nan);
  std::array<int, kExperts> ids;
  for (int i = 0; i < 400; ++i) {
    for (int j = 0; j < i % 37; ++j) scores[gen() % kExperts] = choices[gen() % choices.size()];
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + kTopK, ids.end(), [&](int a, int b) {
      const auto ka = Hy4RouteKey(scores[a]), kb = Hy4RouteKey(scores[b]);
      return ka == kb ? a < b : ka > kb;
    });
    const auto expected = TopIds(scores, kTopK);
    assert(std::equal(expected.begin(), expected.end(), ids.begin()));
  }
}
}  // namespace

int main() {
  ProjectionPolicy();
  SwaSlabLimits();
  StagedPrefill();
  ResidentInput();
  ScratchPitch();
  RotaryAndGraph();
  ExpertWidths();
  RouteOrder();
}
