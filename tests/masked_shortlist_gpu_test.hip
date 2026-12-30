// Device selection must ignore disallowed winners without hiding invalid model logits.
#include "../engine/runtime/sampling_topk_gpu.h"
#include "../engine/runtime/constraint_forced.h"
#include "../engine/runtime/sampling_shortlist.h"
#include <cassert>
#include <cstdio>
#include <random>

using namespace crucible;
using namespace crucible::sampling;

int main() {
  constexpr int n = 8195, stride = n + 9, words = (n + 31) / 32, rows = 8;
  std::mt19937 rng(13371);
  GpuShortlist gpu;
  float* device = nullptr;
  Shortlist* scratch = nullptr;
  HIP_OK(hipMalloc(&scratch, sizeof(Shortlist)));
  std::vector<float> logits(stride * rows);
  HIP_OK(hipMalloc(&device, logits.size() * sizeof(float)));
  std::vector<uint32_t> masks(words * rows);
  ShortlistRowSpecs specs{};
  std::vector<int> seen{1, 1, 5, 6, 8, n - 1};
  PenaltyHistory history(seen, 1, n);
  int hits = 0, misses = 0;
  for (int pass = 0; pass < 132; ++pass) {
    std::fill(masks.begin(), masks.end(), 0u);
    for (int r = 0; r < rows; ++r) {
      auto* x = logits.data() + stride * r;
      auto* mask = masks.data() + words * r;
      specs.k[r] = r == 0 ? 1 : 20;
      specs.margin[r] = r % 2 ? 1.5f : 0.f;
      for (int i = 0; i < n; ++i) {
        x[i] = pass == 0 ? 1.f : float(rng() % 10000) / 150.f - 70.f;
        if ((i + r) % 4 || i == n - 1) mask[i / 32] |= 1u << (i % 32);
      }
      x[n - 1] = pass == 0 ? 1.f : 3.f;
      x[5] = x[6] = pass == 0 ? 1.f : 3.f;
      const int illegal = (4 - r % 4) % 4;
      x[illegal] = pass == 1 ? NAN : pass == 2 ? INFINITY : 1234.f;
      if (pass == 3) {
        x[1] = std::numeric_limits<float>::denorm_min();
        x[5] = -x[1];
        x[6] = x[n - 1] = 0;
      }
    }
    HIP_OK(hipMemcpy(device, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice));
    auto packets = gpu.SelectMaskedPackets(device, rows, stride, n, specs, masks);
    assert(packets.size() == rows);
    for (int r = 0; r < rows; ++r) {
      const auto& p = packets[r];
      if (pass == 0) {
        assert(p.count > kShortlistCapacity);
        assert(!DrawMaskedPacket(p, Options{}, history, masks, pass));
        continue;
      }
      if (pass < 3) { assert(p.invalid); continue; }
      Options o;
      o.temperature = r ? .75 : 0;
      o.top_k = r ? 20 : 0;
      o.top_p = .9;
      o.min_p = .01;
      o.presence_penalty = specs.margin[r];
      o.seed = rng();
      const auto mask = std::span<const uint32_t>(masks).subspan(r * words, words);
      const auto begin = logits.begin() + r * stride;
      std::vector<float> full(begin, begin + n);
      history.Apply(full, o);
      const int expected = MaskedKeyedDraw(full, o, mask, o.seed, pass);
      auto actual = DrawMaskedPacket(p, o, history, mask, pass);
      if (!actual) ++misses;
      else { assert(*actual == expected); ++hits; }
      if (actual) std::printf("%d %d\n", expected, *actual);
      if (pass > 3 && !r) {
        assert(actual);
        const auto raw = std::span<const float>(logits).first(n);
        for (int filter = 0; filter < 3; ++filter) {
          Options wide;
          wide.temperature = .6;
          wide.top_p = filter == 1 ? .85 : 1;
          wide.min_p = filter == 2 ? .01 : 0;
          wide.seed = o.seed;
          auto list = CollectShortlists<true>(device, n, {&*actual, 1}, wide, pass, scratch, gpu.MaskRow(0, n));
          auto draw = ShortlistDraw(list.front(), wide, pass);
          const int ref = MaskedKeyedDraw(raw, wide, mask, wide.seed, pass);
          assert(draw && *draw == ref);
          std::printf("%d %d\n", ref, *draw);
        }
      }
    }
  }
  assert(hits == 1032 && misses == 0);
  // Row 0 has fewer than k choices. Row 1 is disabled. Row 2 has an empty mask.
  std::fill(masks.begin(), masks.end(), 0u);
  masks[0] = 1u << 5;
  specs.k[0] = 20;
  specs.k[1] = 0;
  auto partial = gpu.SelectMaskedPackets(device, rows, stride, n, specs, masks);
  assert(partial.size() == rows && partial[0].count == 1 && partial[0].items[0].token == 5);
  assert(partial[1].invalid && !partial[1].count && !partial[2].count);
  Options o;
  o.temperature = 1;
  o.top_k = 20;
  assert(DrawMaskedPacket(partial.front(), o, history, masks, 71) == 5);
  o.presence_penalty = -1;
  assert(DrawMaskedPacket(partial.front(), o, history, masks, 71) == 5);
  // Token 1 starts outside the raw top-k. Repetition and frequency penalties can raise it above the peak.
  std::fill(logits.begin(), logits.end(), -100.f);
  logits[1] = 2.5f;
  logits[100] = 4.f;
  logits[101] = 3.f;
  std::fill(masks.begin(), masks.end(), ~0u);
  HIP_OK(hipMemcpy(device, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice));
  specs.k[0] = 1;
  o.top_k = 1;
  o.repetition_penalty = .9;
  o.frequency_penalty = -.25;
  auto raw = gpu.SelectMaskedPackets(device, 1, stride, n, specs, std::span(masks).first(words));
  assert(!DrawMaskedPacket(raw.front(), o, history, masks, 71));
  auto include = PromotionMask(history, {}, n, true);
  auto covered = gpu.SelectMaskedPackets(device, 1, stride, n, specs, std::span(masks).first(words), include);
  assert(DrawMaskedPacket(covered.front(), o, history, masks, 71) == 1);
  // The adjusted maximum is larger than every raw score. Rebuild the shifted tail and race
  // without reading a full row back, including every low-raw candidate with a penalty.
  o.top_k = 0;
  for (int rule = 0; rule < 3; ++rule) {
    o.top_p = rule == 1 ? .9 : 1.;
    o.min_p = rule == 2 ? .05 : 0.;
    auto full = std::vector<float>(logits.begin(), logits.begin() + n);
    history.Apply(full, o);
    const int peak = 1;
    for (uint64_t pos = 0; pos < 32; ++pos) {
      const auto lists = CollectShortlists<true>(device, n, {&peak, 1}, o, pos, scratch, gpu.MaskRow(0, n),
                                                 gpu.RequiredMask(), &history, full[peak]);
      auto actual = ShortlistDraw(lists.front(), o, pos);
      const int expected = MaskedKeyedDraw(full, o, masks, o.seed, pos);
      assert(actual && *actual == expected);
    }
  }
  o.top_k = kShortlistMaxK + 1;
  assert(!DrawMaskedPacket(covered.front(), o, history, masks, 71));
  assert(gpu.SelectMaskedPackets(device, rows, stride, n, specs, std::span(masks).first(1)).empty());
  std::fprintf(stderr, "masked verified=%d fallback=%d\n", hits, misses);
  // A quarter-unit histogram straddles the first nucleus boundary. The actual omitted
  // mass puts the crossing at token zero, so this row must certify without a full copy.
  std::fill(logits.begin(), logits.end(), -8.11f);
  logits[0] = 0;
  logits[1] = -1;
  HIP_OK(hipMemcpy(device, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice));
  const int peak = 0;
  Options boundary;
  boundary.temperature = 1;
  boundary.top_p = .25;
  const auto bits = std::span(masks).first(words);
  assert(MaskedKeyedDraw(std::span(logits).first(n), boundary, bits, 0, 0) == 0);
  assert(!gpu.SelectMaskedPackets(device, 1, stride, n, specs, bits).empty());
  const auto tail = CollectShortlists(device, n, {&peak, 1}, boundary, 0, scratch, gpu.MaskRow(0, n));
  assert(ShortlistDraw(tail.front(), boundary, 0) == 0);
  HIP_OK(hipFree(scratch));
  HIP_OK(hipFree(device));
}
