// CPU-only checks for the format, geometry, reference equations and selector order.
#include "kernel_dsa_ref.h"
#include "../../engine/model/nemochonk/kernels/dsa.h"

#include <bit>

using dsa_ref::check;
namespace nk = crucible::nemochonk::kernels;
namespace dd = nk::dsa_detail;

int main() {
  for (int sign : {1, -1}) {
    for (int c = 0; c <= 126; ++c) {
      const float value = sign * dsa_ref::fp8(c);
      check(dd::encode(value) == dsa_ref::encode(value), "E4M3FN round trip");
      if (c == 126) continue;
      const float half = sign * (dsa_ref::fp8(c) + dsa_ref::fp8(c + 1)) / 2;
      for (float t : {std::nextafter(half, -dsa_ref::inf), half, std::nextafter(half, dsa_ref::inf)}) {
        check(dd::encode(t) == dsa_ref::encode(t), "E4M3FN boundary");
      }
    }
  }
  check(dd::encode(999) == 126 && dd::encode(-999) == 254, "finite saturation");
  for (unsigned a = 0; a < 256; ++a) {
    for (unsigned b = 0; b < 256; ++b) {
      if ((a & 127) == 127 || (b & 127) == 127) continue;
      const uint32_t packed = dd::half_pair(a | (b << 16) | 0xff00ff00u);
      for (unsigned i = 0; i < 2; ++i) {
        const auto v = std::bit_cast<_Float16>(uint16_t(packed >> (16 * i)));
        const float expected = dsa_ref::fp8(i ? b : a);
        check(std::bit_cast<unsigned>(float(v) * 256) == std::bit_cast<unsigned>(expected),
              "packed finite E4M3FN widening");
        check(dd::index_units(v) == expected * 512.0f, "exact fixed-point index operand");
      }
    }
  }
  // Probe the first rounding midpoint above each power of two in the dot range.
  for (int bit = 0; bit <= 42; ++bit) {
    const int64_t unit = int64_t(1) << bit, half = unit >> 24;
    for (int sign : {1, -1}) {
      for (int delta = -1; delta <= 1; ++delta) {
        const int64_t sum = sign * (unit + half + delta);
        check(dd::index_dot(sum) == float(double(sum) * 0x1p-18), "fixed-point dot rounding");
      }
    }
  }
  check(dd::scale(0) == 0, "zero scale");
  // The FP32 division rounds to zero through the halfway point at 224 * 2^-149.
  for (int n : {1, 224, 225}) {
    const float x = n * 0x1p-149f;
    const float expected = n <= 224 ? 0.0f : 0x1p-126f;
    check(dd::scale(x) == expected && dsa_ref::scale(x) == expected, "scale quotient underflow");
  }
  check(dd::scale(0x1.ep127f) == 0x1p120f && dsa_ref::scale(0x1.ep127f) == 0x1p120f,
        "largest FP8 block scale");
  // At this BF16 midpoint ties-to-even selects code 120. Decoding would overflow FP32.
  constexpr float limit = 0x1.fp127f;
  for (float x : {std::nextafter(limit, 0.0f), limit}) {
    const float s = dd::scale(x);
    const uint8_t code = dd::encode(x / s);
    check(s == 0x1p120f && code == (x < limit ? 119 : 120), "FP8 cache overflow boundary");
    check(std::isfinite(dsa_ref::fp8(code) * s) == (x < limit), "decoded FP32 range");
  }
  for (int e = -126; e <= 119; ++e) {
    const float edge = std::ldexp(448.0f, e);
    for (float x : {std::nextafter(edge, 0.0f), edge, std::nextafter(edge, dsa_ref::inf)}) {
      check(dd::scale(x) == dsa_ref::scale(x), "power-of-two scale edge");
    }
  }
  check(dd::score_key(0) == dd::score_key(-0.0f), "tie on signed zero");
  for (float invalid : {dsa_ref::inf, -dsa_ref::inf, std::numeric_limits<float>::quiet_NaN()}) {
    check(dd::score_key(invalid) == 0, "nonfinite score exclusion");
  }
  unsigned previous = 0;
  for (float score : {-1e30f, -3.0f, -1e-10f, 0.0f, 1e-30f, 1.0f, 1e30f}) {
    check(dd::score_key(score) > previous, "radix score order");
    previous = dd::score_key(score);
  }
  constexpr nk::DsaBatch shape{6, 3, -1};
  for (int i = 0; i < 6; ++i) check(shape.visible(i) == std::min(i, 3), "causal boundary");
  check(nk::dsa_workspace_bytes(1, 1) == 0, "unsplit storage");
  check(nk::dsa_workspace_bytes(3, 7) == 3 * 7 * 16 * 2064, "split storage with residuals");

  // Signed gates act after ReLU. The second key starts a new page.
  std::array<uint8_t, 8448 * 2> pages{};
  std::array<uint8_t, 528> index_q{};
  for (int h = 0; h < 4; ++h) {
    index_q[h * 128] = h == 3 ? 184 : 56;  // -1, +1
    dsa_ref::write(index_q.data() + 512 + h * 4, float(h - 2));
  }
  pages[8448] = 64;  // 2
  dsa_ref::write(pages.data() + 8448 + 8192, 0.5f);
  check(dsa_ref::score(index_q.data(), pages.data(), 64) == -3.0f, "signed index score");
  const float scores[] = {-1, 2, 2, 3, 2, dsa_ref::inf, 3};
  check(dsa_ref::select(scores, 6, 3) == std::vector<int>({1, 2, 3}), "tie and mask");

  std::array<uint8_t, 528 * 2> kv{};
  std::array<float, 4096> q{}, out{};
  std::array<float, 16> lse{};
  kv[256] = 56;
  kv[528 + 256] = 64;
  dsa_ref::write(kv.data() + 520, 4.0f);
  dsa_ref::write(kv.data() + 528 + 520, 1.0f);
  const int ids[] = {1, -1, 0, 2};
  for (int n = 0; n <= 2; ++n) {
    dsa_ref::attention(q.data(), kv.data(), ids, 4, n, out.data(), lse.data());
    check(out[0] == (n == 0 ? 0 : n == 1 ? 4 : 3), "masked uniform softmax");
    check(lse[15] == (n ? std::log(float(n)) : dsa_ref::inf), "empty LSE convention");
  }
  // The independent compensated oracle must retain the small signed residual.
  std::array<uint8_t, 528 * 3> cancelled{};
  constexpr float small = 0x1p-16f;
  const int all[] = {0, 1, 2};
  for (int t = 0; t < 3; ++t) {
    cancelled[528 * t + 256] = t == 0 ? 126 : t == 1 ? 56 : 254;
    dsa_ref::write(cancelled.data() + 528 * t + 520, t == 1 ? small : 1.0f);
  }
  dsa_ref::attention(q.data(), cancelled.data(), all, 3, 3, out.data(), lse.data());
  check(out[0] == 0, "serial FP32 cancellation fixture");
  dsa_ref::attention<true>(q.data(), cancelled.data(), all, 3, 3, out.data(), lse.data());
  check(out[0] == small / 3, "compensated FP32 softmax");
  // Windowed panel scoring geometry and dispatch guards (context > kPanelLimit).
  static_assert(dd::kPanelLimit == 32768);
  static_assert(dd::kPanelWindow > 0 && dd::kPanelWindow <= dd::kPanelLimit && (dd::kPanelWindow % 64) == 0);
  static_assert(dd::kPanelMinQueries == 4 * dd::kQueryTiles);
  check(nk::dsa_panel_scratch_panels(0, 8, dd::kPanelWindow) == 0, "empty context panels");
  check(nk::dsa_panel_scratch_panels(65536, 0, dd::kPanelWindow) == 0, "empty queries panels");
  check(nk::dsa_panel_scratch_panels(65536, 8, -16) == 0, "negative window rejected");
  check(nk::dsa_panel_scratch_panels(65536, 8, 17) == 0, "misaligned window rejected");
  check(nk::dsa_panel_scratch_panels(2115, 19, 0) == (2115 + 15) / 16 + (19 + 3) / 4, "single window panels");
  check(nk::dsa_panel_scratch_panels(2115, 19, dd::kPanelWindow) == (2115 + 15) / 16 + (19 + 3) / 4,
        "context within window uses exact context panels");
  check(nk::dsa_panel_scratch_panels(nk::kDsaContext, 256, dd::kPanelWindow) ==
            size_t(dd::kPanelWindow / 16) + 64,
        "1M context windowed panels stay bounded");
  check(!nk::dsa_use_windowed_panel_scores(false, false, true, 65536, 128), "exact/decode stays scalar");
  check(!nk::dsa_use_windowed_panel_scores(true, true, true, 65536, 128), "draft stays scalar");
  check(!nk::dsa_use_windowed_panel_scores(true, false, false, 65536, 128), "null scratch stays scalar");
  check(!nk::dsa_use_windowed_panel_scores(true, false, true, dd::kPanelLimit, 256), "context<=limit uses single panel");
  check(!nk::dsa_use_windowed_panel_scores(true, false, true, dd::kPanelLimit + 1, dd::kPanelMinQueries - 1),
        "small tail stays scalar");
  check(nk::dsa_use_windowed_panel_scores(true, false, true, dd::kPanelLimit + 1, dd::kPanelMinQueries),
        "context>limit at min queries uses windowed panel");
  check(nk::dsa_use_windowed_panel_scores(true, false, true, nk::kDsaContext, 8),
        "1M context at 8-query score limit uses windowed panel");
  std::puts("DSA host: finite FP8 pairs, rounding, scales, radix order, masks and oracle passed");
}
