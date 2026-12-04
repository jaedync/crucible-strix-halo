// Host unit tests for Qwen4-35B-A3B-FP8 math: OCP FP8 E4M3FN decoding (all 256 codes),
// 128x128 block-scaled FP8 matmul, BF16 matmul, and FP8 PLE lookup.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../engine/layers/qwen4_math.h"

namespace {

using namespace crucible::qwen4;

void TestAll256E4m3FnCodes() {
  for (int code = 0; code < 256; ++code) {
    const uint8_t b = static_cast<uint8_t>(code);
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 15;
    const int mant = b & 7;
    const float got = E4m3FnToF32(b);
    if (exp == 15 && mant == 7) {
      assert(std::isnan(got));
      continue;
    }
    double expected = 0.0;
    if (exp == 0) {
      expected = std::ldexp(static_cast<double>(mant), -9);
    } else {
      expected = std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
    }
    if (sign) expected = -expected;
    const float exp_f = static_cast<float>(expected);
    assert(F32ToBits(got) == F32ToBits(exp_f));
    assert(F32ToBits(E4m3FnFiniteToF32(b)) == F32ToBits(exp_f));
    // Every finite E4M3FN value has bottom 16 bits zero in IEEE FP32 (exact BF16) and exact FP16.
    assert((F32ToBits(got) & 0xffffu) == 0u);
    assert(static_cast<float>(E4m3FnFiniteToF16(b)) == exp_f);
    assert(Bf16ToF32(static_cast<uint16_t>(F32ToBits(got) >> 16)) == exp_f);
  }
  // Spot-check canonical OCP E4M3FN landmarks.
  assert(E4m3FnToF32(0x00) == 0.0f && !std::signbit(E4m3FnToF32(0x00)));
  assert(E4m3FnToF32(0x80) == 0.0f && std::signbit(E4m3FnToF32(0x80)));
  assert(E4m3FnToF32(0x01) == 1.0f / 512.0f);
  assert(E4m3FnToF32(0x07) == 7.0f / 512.0f);
  assert(E4m3FnToF32(0x08) == 1.0f / 64.0f);
  assert(E4m3FnToF32(0x38) == 1.0f);
  assert(E4m3FnToF32(0x7e) == 448.0f);
  assert(E4m3FnToF32(0xfe) == -448.0f);
}

void TestBf16RoundTrip() {
  assert(Bf16ToF32(F32ToBf16(1.0f)) == 1.0f);
  assert(Bf16ToF32(F32ToBf16(-3.5f)) == -3.5f);
  assert(std::isnan(Bf16ToF32(F32ToBf16(NAN))));
  // Round-to-nearest-even tie check: 1.0 + 0.5 ULP (even LSB -> round down), 1.0 + 1.5 ULP (odd LSB -> round up).
  const uint32_t one = 0x3f800000u;
  assert(F32ToBf16(BitsToF32(one + 0x00008000u)) == 0x3f80u);
  assert(F32ToBf16(BitsToF32(one + 0x00018000u)) == 0x3f82u);
}

void TestFp8Block128MatmulAndPle() {
  constexpr int O = 256, I = 256, R = 3;
  std::vector<uint8_t> codes(O * I);
  for (int o = 0; o < O; ++o) {
    for (int i = 0; i < I; ++i) {
      uint8_t c = static_cast<uint8_t>((o * 31 + i * 17) & 0xff);
      if ((c & 0x7fu) == 0x7fu) c ^= 1u;  // keep finite
      codes[o * I + i] = c;
    }
  }
  const std::vector<float> scales = {0.015625f, 0.03125f, 0.0078125f, 0.0625f};
  std::vector<float> x(R * I);
  for (int idx = 0; idx < R * I; ++idx) x[idx] = static_cast<float>((idx % 13) - 6) * 0.125f;

  std::vector<float> y(R * O, 0.f);
  RefFp8BlockMatmul(codes.data(), scales.data(), O, I, x.data(), R, y.data());

  for (int r = 0; r < R; ++r) {
    for (int o = 0; o < O; ++o) {
      double ref = 0.0;
      for (int i = 0; i < I; ++i) ref += static_cast<double>(Fp8BlockWeight(codes.data(), scales.data(), I, o, i)) * x[r * I + i];
      assert(std::fabs(y[r * O + o] - static_cast<float>(ref)) < 1e-4f);
    }
  }

  // PLE FP8 scalar scale check
  const float ple_scale = 0.0025f;
  assert(std::fabs(PleFp8Value(0x38, ple_scale) - static_cast<float>(static_cast<_Float16>(ple_scale))) == 0.0f);
  assert(PleFp8Value(0x00, ple_scale) == 0.0f);
}

void TestBf16Matmul() {
  constexpr int O = 64, I = 128, R = 2;
  std::vector<uint16_t> w(O * I);
  for (int idx = 0; idx < O * I; ++idx) w[idx] = F32ToBf16(static_cast<float>((idx % 19) - 9) * 0.25f);
  std::vector<float> x(R * I);
  for (int idx = 0; idx < R * I; ++idx) x[idx] = static_cast<float>((idx % 11) - 5) * 0.5f;
  std::vector<float> y(R * O, 0.f);
  RefBf16Matmul(w.data(), O, I, x.data(), R, y.data());
  for (int r = 0; r < R; ++r) {
    for (int o = 0; o < O; ++o) {
      float ref = 0.f;
      for (int i = 0; i < I; ++i) ref += Bf16ToF32(w[o * I + i]) * x[r * I + i];
      assert(std::fabs(y[r * O + o] - ref) < 1e-5f);
    }
  }
}

}  // namespace

int main() {
  TestAll256E4m3FnCodes();
  TestBf16RoundTrip();
  TestFp8Block128MatmulAndPle();
  TestBf16Matmul();
  std::printf("qwen4_math_test: ALL PASS (256 E4M3FN codes + BF16 + block-128 FP8 + PLE)\n");
  return 0;
}
