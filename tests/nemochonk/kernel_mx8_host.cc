// SPDX-License-Identifier: Apache-2.0
// Run with no arguments, with the dense and scales samples, or with shard 1.
#include "../../bench/nemochonk_kernels/mx8_data.h"

#include <array>
#include <bit>
#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx = mx8_data;

namespace {
void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template<class Exception, class F> void Reject(F f) {
  try {
    f();
  } catch (const Exception&) {
    return;
  }
  throw std::runtime_error("accepted invalid input");
}

void TestCodes() {
  // Build the finite codebook from the E4M3FN definition. Search by distance,
  // independently of the oracle's exponent and rounding arithmetic.
  std::array<float, 127> value{};
  for (int i = 0; i <= 126; ++i) {
    const int e = i / 8;
    value[i] = e ? std::ldexp(1.f + (i % 8) / 8.f, e - 7) : std::ldexp(float(i), -9);
    for (int sign : {0, 128}) {
      const float expected = sign ? -value[i] : value[i];
      Check(std::bit_cast<uint32_t>(mx::Decode(sign | i)) == std::bit_cast<uint32_t>(expected), "E4M3FN decode");
    }
  }
  for (int code : {127, 255}) {
    Check(std::isnan(mx::Decode(code)) && mx::Encode(mx::Decode(code)) == code, "signed E4M3FN NaN");
  }
  for (uint32_t b = 0; b < 65536; ++b) {
    const float x = std::bit_cast<float>(b << 16);
    Check(std::bit_cast<uint32_t>(mx::Expand(b)) == b << 16, "BF16 expansion");
    const float a = std::abs(x);
    int best = 0;
    if (std::isnan(x)) best = 127;
    else if (a >= 448) best = 126;
    else {
      for (int i = 1; i <= 126; ++i) {
        const float d = std::abs(a - value[i]);
        const float prior = std::abs(a - value[best]);
        if (d < prior || (d == prior && !(i & 1))) best = i;
      }
    }
    Check(mx::Encode(x) == (((b >> 8) & 128) | best), "BF16 to E4M3FN");
  }
  Check(mx::Encode(std::bit_cast<float>(0x7f800001u)) == 127, "NaN with low payload bit");
  for (int i = 0; i < 126; ++i) {
    const float tie = (value[i] + value[i + 1]) / 2;
    const float below = std::nextafter(tie, 0.f), above = std::nextafter(tie, 448.f);
    Check(mx::Encode(below) == i && mx::Encode(tie) == i + (i & 1) && mx::Encode(above) == i + 1 &&
              mx::Encode(-below) == 128 + i && mx::Encode(-above) == 129 + i, "E4M3FN midpoint");
  }
  for (int e = 1; e <= 254; ++e) {
    Check(mx::ScaleExponent(std::ldexp(1.f, e - 127)) == e, "E8M0 scale");
  }
  for (float bad : {0.f, -0.f, -1.f, 0x1p-127f, 1.5f, std::nextafter(1.f, 2.f), INFINITY, -INFINITY, NAN}) {
    Reject<std::invalid_argument>([&] { mx::ScaleExponent(bad); });
  }
}

void TestErrors() {
  mx::Errors e;
  e.Add(0x3f80, 1.f + 0x1p-8f);  // BF16 midpoint, ties to 1.
  e.Add(0x4000, 1.f);
  e.Add(0x8000, 0.f);  // Signed zeros differ in bits only.
  Check(e.count == 3 && e.changed == 2 && e.max_abs == 1 && e.Rms() == std::sqrt(1. / 3) &&
            e.RelativeRms() == std::sqrt(1. / 5), "BF16 error summary");
  Reject<std::invalid_argument>([&] { e.Add(0, INFINITY); });
  Reject<std::invalid_argument>([&] { e.Add(0x7fc0, 0.f); });
  mx::Errors zeros;
  zeros.Add(0, 0.f);
  Check(zeros.RelativeRms() == 0, "zero reference and zero error");
  zeros.Add(0, 1.f);
  Check(std::isinf(zeros.RelativeRms()), "zero reference with nonzero error");
}

void TestHeader() {
  const std::string json = R"({"layers.1.x.qscale_weight":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]},)"
                           R"("layers.1.x.weight":{"dtype":"BF16","shape":[1,32],"data_offsets":[4,68]},)"
                           R"("mtp_layers.0.x.qscale_weight":{"dtype":"F32","shape":[1,1],"data_offsets":[68,72]}})";
  const auto pairs = mx::detail::Pairs(json, 72);
  Check(pairs.size() == 1 && pairs[0].name == "layers.1.x.weight" && pairs[0].n == 1 && pairs[0].k == 32 &&
            pairs[0].scale == 0 && pairs[0].weight == 4, "trunk pair selection");
  auto bad = [&](const std::string& from, const std::string& to) {
    auto copy = json;
    copy.replace(copy.find(from), from.size(), to);
    Reject<std::runtime_error>([&] { mx::detail::Pairs(copy, 72); });
  };
  bad("4,68", "3,67");
  bad("4,68", "4,69");
  bad("[0,4]", "[-1,3]");
  bad("[1,1]", "[1]");
  bad("[1,32]", "[2,16]");
  bad("[1,32]", "[9223372036854775807,32]");
  bad("BF16", "F16");
  bad("F32", "I32");
  bad("x.weight", "y.weight");
  bad("mtp_layers.0", "layers.1");
  Reject<std::runtime_error>([&] { mx::detail::Pairs(json, 71); });
}

template<class T> std::vector<T> Sample(const char* path, size_t count) {
  std::ifstream in(path, std::ios::binary);
  std::vector<T> v(count);
  Check(in.read(reinterpret_cast<char*>(v.data()), count * sizeof(T)) && in.peek() == EOF, "invalid sample size");
  return v;
}

void RoundTrip(const mx::Matrix& m, mx::Errors& errors) {
  Check(m.weight.size() == size_t(m.n) * m.k && 32 * m.scale.size() == m.weight.size(), "matrix size");
  for (size_t group = 0; group < m.scale.size(); ++group) {
    const float scale = m.scale[group];
    mx::ScaleExponent(scale);
    for (size_t j = 0; j < 32; ++j) {
      const uint16_t w = m.weight[group * 32 + j];
      const uint8_t code = mx::Encode(mx::Expand(w) / scale);
      errors.Add(w, mx::Decode(code) * scale);
    }
  }
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc > 3) throw std::invalid_argument("usage: kernel_mx8_host [SHARD | DENSE SCALES]");
  TestCodes();
  TestErrors();
  TestHeader();
  std::puts("PASS MXFP8: 65536 BF16 codes, 126 midpoints, scales, error summary and offsets");
  if (argc == 1) return 0;
  mx::Errors e;
  int matrices = 0;
  if (argc == 3) {
    RoundTrip({"dense", 256, 3072, Sample<uint16_t>(argv[1], 256 * 3072), Sample<float>(argv[2], 256 * 96)}, e);
    ++matrices;
    // Independent nearest-code search on the pinned samples from samples.py.
    Check(e.changed == 738642 && e.max_abs == 0x1p-8 && std::abs(e.Rms() - 0.0005197188480942308) < 1e-14 &&
              std::abs(e.RelativeRms() - 0.026750382594317897) < 1e-12, "native sample error mismatch");
  } else {
    mx::Each(argv[1], [&](const mx::Matrix& m) {
      RoundTrip(m, e);
      ++matrices;
    });
    Check(matrices == 104 && e.count == 1233125376, "incomplete trunk");
  }
  std::printf("PASS matrices=%d weights=%" PRIu64 " bit_equal=%" PRIu64 " changed=%" PRIu64
              " rms=%.12g relative_rms=%.12g max_abs=%.12g\n",
              matrices, e.count, e.count - e.changed, e.changed, e.Rms(), e.RelativeRms(), e.max_abs);
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
