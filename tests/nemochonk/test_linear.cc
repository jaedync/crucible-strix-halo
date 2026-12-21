// Standalone: c++ -std=c++20 -I. tests/nemochonk/test_linear.cc -o test_linear
#include "../../engine/model/nemochonk/linear.h"
#include "../../engine/model/nemochonk/kernels/panel_layout.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
using namespace crucible::nemochonk;

void check(bool pass, const char* message) {
  if (!pass) throw std::runtime_error(message);
}

// All inputs to this helper are exactly representable in BF16.
uint16_t bf(float x) { return std::bit_cast<uint32_t>(x) >> 16; }

void e4m3() {
  using namespace linear_detail;
  // Exercise both sides of every bin boundary, including zero, subnormal
  // values, the transition to a new exponent, and the finite exponent 15.
  const auto value = [](int i) {
    return i < 8 ? i / 512.f : std::ldexp(8.f + (i & 7), (i >> 3) - 10);
  };
  for (int s : {0, 128}) {
    const float sign = s ? -1.f : 1.f;
    for (int i = 0; i <= 126; ++i) {
      const float v = value(i) * sign;
      check(pack_e4m3(v) == s + i, "FP8 encode");
      check(std::bit_cast<uint32_t>(unpack_e4m3(s + i)) == std::bit_cast<uint32_t>(v),
            "FP8 decode");
      if (i == 126) break;
      const float mid = (value(i) + value(i + 1)) * 0.5f * sign;
      check(pack_e4m3(std::nextafter(mid, 0.f)) == s + i, "FP8 round down");
      check(pack_e4m3(mid) == s + i + (i & 1), "FP8 nearest even");
      check(pack_e4m3(std::nextafter(mid, sign * 448.f)) == s + i + 1, "FP8 round up");
    }
    check(pack_e4m3(sign * 65536.f) == s + 126, "FP8 saturation");
    check(std::isnan(unpack_e4m3(s + 127)), "FP8 reserved code");
  }
}

template<int Rows>
void panel_layout() {
  using namespace kernels::g64;
  for (int m = 1; m <= 4096; ++m) {
    const int padded = PanelRows(m);
    check(padded >= m && padded - m < 128 && padded % 128 == 0 && padded <= 4096, "BF16 panel capacity");
    for (int cols : {1, 6, 24, 32, 96, 144}) {
      std::array<bool, 32 * 144> seen{};
      const int blocks = ((m + Rows - 1) / Rows) * cols;
      for (int id = 0; id < blocks; ++id) {
        const auto [cx, ry] = ProductTile<Rows, true>(id, cols, m);
        check(cx >= 0 && cx < cols && ry >= 0 && ry * Rows < m, "panel outside grid");
        check(!seen[ry * cols + cx], "duplicate panel");
        seen[ry * cols + cx] = true;
        if (((m + Rows - 1) / Rows * Rows) % 512 == 0) {
          const auto full = ProductTile<Rows, false>(id, cols, m);
          check(full.cx == cx && full.ry == ry, "aligned swizzle");
          constexpr int group = 512 / Rows;
          check(id == (ry / group * cols + cx) * group + ry % group, "512-row strip order");
        }
      }
    }
  }
}

void dense() {
  // Odd K, BF16 ties in both directions, and a distinct second row.
  const float x[]{1.00390625f, 1.01171875f, -2.f, -4.f, 3.f, 0.f};
  const uint16_t w[]{bf(2), bf(1), bf(-1), bf(0), bf(-1), bf(2)};
  float y[4]{};
  cpu_linear(y, x, w, nullptr, 2, 2, 3);
  check(y[0] == 5.015625f && y[1] == -5.015625f && y[2] == -5 && y[3] == -3,
        "BF16 matrix projection");

  // Use a unit projection to read back the dynamic activation quantizer.
  // amax=448 maps to scale 1, while amax=450 requires scale 2.
  std::array<float, 128> a{};
  a[0] = 448; a[1] = 1.0625f; a[2] = 1.1875f; a[3] = -0x1p-9f;
  a[32] = 450; a[33] = 0x1p-9f; a[34] = -0x1.8p-8f;
  // The first block of the second row contains only zeros.
  a[96] = -14; a[97] = 0x1p-14f;
  std::array<uint16_t, 64 * 64> unit{};
  std::array<float, 64 * 2> scale{};
  scale.fill(1.f);
  for (int i = 0; i < 64; ++i) unit[65 * i] = bf(1);
  std::array<float, 128> b{};
  cpu_linear(b.data(), a.data(), unit.data(), scale.data(), 2, 64, 64);
  a[1] = 1; a[2] = 1.25f; a[32] = 448; a[33] = 0; a[34] = -0x1p-7f;
  check(a == b, "dynamic activation scale, ties, signed values or zero block");

  // Weight scales are per row and per input block. Rounding must occur
  // before the dot product. The second row also tests saturation.
  std::array<uint16_t, 128> q{};
  q[0] = bf(1.1875f); q[32] = bf(0.001953125f);
  q[64] = bf(-0.001953125f); q[96] = bf(500.f);
  const float scales[]{0.25f, 2.f, 1.f, 0.5f};
  a.fill(0.f); a[0] = 2; a[32] = 1;
  cpu_linear(y, a.data(), q.data(), scales, 1, 2, 64);
  check(y[0] == 2.5f && y[1] == 224.f - 0x1p-8f, "scaled FP8 weight projection");
}

void experts() {
  constexpr int k = 64;
  std::array<uint8_t, k> packed{};
  std::array<uint8_t, k> other{};
  const uint8_t scale[]{127, 128, 125, 126};
  const uint8_t other_scale[]{129, 127, 128, 127};
  std::array<const uint8_t*, 512> w{}, s{};
  w[0] = packed.data(); s[0] = scale;
  w[511] = other.data(); s[511] = other_scale;
  constexpr float table[]{0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
  // Each byte holds the lower K element in its low nibble.
  for (int i = 0; i < 8; ++i) packed[i] = (2 * i) | ((2 * i + 1) << 4);
  float x[3 * k]{};
  float y[6]{};
  const int ids[]{0, 511, 0};
  for (int i = 0; i < 16; ++i) {
    x[i] = 1.f;
    cpu_experts(y, x, w.data(), s.data(), ids, 1, 2, k, true);
    check(y[0] == (i < 8 ? 1.f : -1.f) * table[i & 7], "FP4 nibble order or value");
    x[i] = 0.f;
  }
  packed[16] = 0x7c; packed[32] = 0x02; packed[48] = 0x03;
  other[0] = 0x06; other[48] = 0x0f;
  x[0] = 1.0625f; x[32] = 2; x[33] = 1;
  x[k] = 1.1875f; x[k + 32] = -1;
  x[2 * k] = 2; x[2 * k + 32] = 1;
  cpu_experts(y, x, w.data(), s.data(), ids, 3, 2, k, true);
  check(y[0] == 4 && y[1] == 1.75f && y[2] == 16 && y[3] == -12 &&
        y[4] == y[0] && y[5] == y[1], "broadcast, repeated IDs or block scales");
  cpu_experts(y, x, w.data(), s.data(), ids, 3, 2, k, false);
  check(y[0] == 4 && y[1] == 1.75f && y[2] == 20 && y[3] == 6 &&
        y[4] == -4 && y[5] == 1.25f, "per-route activations or quantization");
  const uint8_t tiny[]{0, 1, 2, 3};
  s[511] = tiny;
  cpu_experts(y, x, w.data(), s.data(), ids + 1, 1, 2, k, true);
  check(y[0] == 0x1p-125f, "UE8M0 code zero is 2^-127");
}

void validation() {
  cpu_linear(nullptr, nullptr, nullptr, nullptr, 0, 1, 32);
  cpu_experts(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1, 32, false);
  float y = 0, x[32]{}, s = 1;
  uint16_t w[32]{};
  bool rejected = false;
  try { cpu_linear(&y, x, w, &s, 1, 1, 31); }
  catch (const std::invalid_argument&) { rejected = true; }
  check(rejected, "MXFP8 accepts a partial block");
  const uint8_t* experts[512]{};
  int id = 512;
  rejected = false;
  try { cpu_experts(&y, x, experts, experts, &id, 1, 1, 32, true); }
  catch (const std::out_of_range&) { rejected = true; }
  check(rejected, "invalid expert ID");
}
}  // namespace

int main() {
  e4m3();
  panel_layout<128>();
  panel_layout<256>();
  dense();
  experts();
  validation();
  std::puts("NemoChonk linear CPU tests passed");
}
