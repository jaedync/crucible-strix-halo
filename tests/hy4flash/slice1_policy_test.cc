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
  assert(PlanPrefill(63, 512, false, false).ihc_splits == 4);
  assert(PlanPrefill(64, 2048, true, false).expanded_flash);
  assert(!PlanPrefill(64, 2049, true, false).expanded_flash);
  assert(!PlanPrefill(64, 2048, true, true).expanded_flash);
  assert(PlanPrefill(1024, kMaxContext, true, false).route_height == 128);
  assert(PlanPrefill(1023, kMaxContext, true, false).route_height == 32);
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
  Vec scores(kExperts, nan);
  std::array<int, kExperts> ids;
  for (int i = 0; i < 400; ++i) {
    for (int j = 0; j < i % 37; ++j) scores[gen() % kExperts] = choices[gen() % choices.size()];
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + kTopK, ids.end(), [&](int a, int b) {
      return Hy4RouteBefore(scores[a], a, scores[b], b);
    });
    const auto expected = TopIds(scores, kTopK);
    assert(std::equal(expected.begin(), expected.end(), ids.begin()));
  }
}
}  // namespace

int main() {
  ProjectionPolicy();
  ScratchPitch();
  RotaryAndGraph();
  RouteOrder();
}
