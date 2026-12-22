#pragma once

#include <bit>
#include <cstdint>

#include "prefill_policy.h"

namespace crucible::deepseekv41 {

// A homogeneous layer keeps its original single-width dispatch. A mixed layer
// needs independent gate/up and down masks: a width code is not a bit count.
struct Dsv41MoeWidths {
  int gate_up = 0;
  int down = 0;
  uint64_t up_mask = 0;
  uint64_t down_mask = 0;

  static constexpr bool FastWidth(int k) {
    return k == 1 || k == 15 || k == 2 || k == 25 || k == 3 || k == 35 || k == 4;
  }
  // A packet spans eight 16-element tiles. One workgroup writes 128 adjacent columns.
  static constexpr bool CoalescedExact(int k, int slots, int in_dim, int out_dim) {
    return FastWidth(k) && slots > 0 && slots <= 65535 && in_dim > 0 && out_dim > 0 &&
           in_dim % 128 == 0 && out_dim % 128 == 0;
  }
  bool Mixed() const { return (up_mask | down_mask) != 0; }
  bool Grouped() const { return gate_up > 0 && down > 0; }
  bool UseGrouped(int rows) const {
    // A short mixed prefix can cross the eight-row decode boundary when split. Keep
    // FP32 reductions until a full small WMMA tile is possible. Uniform packs keep their cutoff.
    return Grouped() && (Mixed() ? rows >= kDsv41RouteRowsSmall : rows > 8);
  }
  bool Fast() const {
    // Preserve the original reduction and tile height of every uniform layer.
    return Mixed() || (FastWidth(gate_up) && FastWidth(down) && gate_up != 35 && down != 35 &&
                       gate_up != 4 && down != 4);
  }

  template <class F>
  void Each(bool is_down, F visit) const {
    uint64_t mask = is_down ? down_mask : up_mask;
    if (!mask) {
      visit(is_down ? down : gate_up);
      return;
    }
    for (; mask; mask &= mask - 1) visit(std::countr_zero(mask));
  }

  template <class Experts>
  static Dsv41MoeWidths Detect(const Experts& experts) {
    if (experts.empty()) return {};
    const Dsv41MoeWidths first{experts.front().w1.exl3_k, experts.front().w2.exl3_k};
    uint64_t up = 0, dn = 0;
    bool uniform = true, supported = true;
    for (const auto& ex : experts) {
      const int a = ex.w1.exl3_k, b = ex.w2.exl3_k, c = ex.w3.exl3_k;
      if (a <= 0 || b <= 0 || c <= 0) return {};
      uniform &= a == first.gate_up && c == first.gate_up && b == first.down;
      supported &= FastWidth(a) && FastWidth(b) && FastWidth(c);
      if (supported) {
        up |= (uint64_t{1} << a) | (uint64_t{1} << c);
        dn |= uint64_t{1} << b;
      }
    }
    if (uniform) return first;
    if (!supported) return {};
    return {first.gate_up, first.down, up, dn};
  }
};

}  // namespace crucible::deepseekv41
