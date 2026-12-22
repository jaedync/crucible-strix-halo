// SPDX-License-Identifier: Apache-2.0
#include "../../engine/model/nemochonk/kernels/formats.h"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>

namespace fmt = crucible::nemochonk::kernels::format;

static float Decode(int u) {
  const int e = u >> 3;
  return e == 0 ? std::ldexp(float(u), -9) : std::ldexp(1.f + (u & 7) / 8.f, e - 7);
}

static float Closest(float f) {
  if (std::abs(f) >= 448.f) return std::copysign(448.f, f);
  int best = 0;
  for (int c = 1; c <= 126; ++c) {
    float a = std::abs(std::abs(f) - Decode(c));
    float b = std::abs(std::abs(f) - Decode(best));
    if (a < b || (a == b && !(c & 1))) best = c;
  }
  return std::copysign(Decode(best), f);
}

static void Same(float a, float b) {
  assert(std::bit_cast<unsigned>(a) == std::bit_cast<unsigned>(b));
}

int main() {
  constexpr float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  for (int e = 0; e < 255; ++e) {
    float scale = std::ldexp(1.f, e - 127);
    Same(fmt::Scale(e), scale);
    assert(fmt::ValidQScale(scale) == (e > 0));
    for (int v = 0; v < 256; ++v) {
      for (int col = 0; col < 2; ++col) {
        const int code = (v >> (4 * col)) & 15;
        Same(fmt::Weight(v, col, e), scale * ((code & 8) ? -mag[code & 7] : mag[code & 7]));
      }
    }
  }
  for (int e=0;e<253;++e) {
    const fmt::BfTable table(e);
    for (unsigned b=0;b<256;++b) {
      const uint32_t word=0x01010101u*b ^ 0x12345678u;
      uint32_t pairs[4];
      table.Unpack(word,pairs);
      for (int j=0;j<8;++j) {
        uint16_t bits=pairs[j/2]>>(16*(j%2));
        Same(fmt::Expand(bits),fmt::Weight(word>>(8*(j/2)),j,e));
      }
    }
  }
  for (uint32_t e=2;e<=253;++e) {
    const fmt::BfTable table(e), normal(fmt::BfTable::Normal{e*0x01010101u});
    assert(table.lo0==normal.lo0 && table.lo1==normal.lo1 && table.hi0==normal.hi0 && table.hi1==normal.hi1);
  }
  assert(std::isnan(fmt::Scale(255)));
  std::array<uint8_t,16> block{};
  for (int e=0;e<=255;++e) for (int b=0;b<256;++b) {
    block[15]=uint8_t(b);
    const bool finite=std::isfinite(fmt::Weight(b,0,e)) && std::isfinite(fmt::Weight(b,1,e));
    assert(fmt::ValidBlock(block.data(),uint8_t(e))==finite);
  }
  for (float bad : {0.f, -0.f, -1.f, 1.5f, INFINITY, NAN}) assert(!fmt::ValidQScale(bad));
  for (unsigned b = 0; b < 65536; ++b) {
    const float v = std::bit_cast<float>(b << 16);
    if (!std::isfinite(v)) continue;
    assert(fmt::Bfloat(v) == b);
    for (float scale : {0x1p-16f, 1.f, 8.f}) {
      const float ref = Closest(v / scale) * scale;
      Same(fmt::Expand(fmt::Prepare(b, scale)), ref);
    }
  }
  for (int i = -10000; i <= 10000; ++i) {
    const float x = i / 127.f;
    const float z = std::max(0.f, fmt::Expand(fmt::Bfloat(16.f * std::tanh(x / 16.f))));
    Same(fmt::ClampedSquare(x), fmt::Expand(fmt::Bfloat(z*z)));
  }
  puts("Native formats: 130560 packed cases, all finite BF16 codes, 20001 clamp inputs passed");
}
