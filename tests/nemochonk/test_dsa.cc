// Standalone C++20 test. No HIP headers, runtime, or checkpoint required.
#include "../../engine/model/nemochonk/dsa.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace crucible::nemochonk;

namespace {

static_assert(dsa_row_bytes(false) == 660);
static_assert(dsa_row_bytes(true) == 1156);
static_assert(dsa_scratch_bytes(1 << 20) == 4456448);

#define CHECK(expr)                                                        \
  do {                                                                     \
    if (!(expr)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

struct Inputs {
  float q[16 * 256]{};
  float k[256]{};
  float v[256]{};
  float iq[4 * 128]{};
  float ik[128]{};
  float iw[4]{};
};

struct Session {
  bool mtp;
  size_t stride;
  std::vector<uint8_t> cache;
  std::vector<uint8_t> scratch;
  std::array<float, 4096> y{};

  Session(bool draft, int capacity)
      : mtp(draft), stride(dsa_row_bytes(mtp)), cache(capacity * stride, 0xa5),
        scratch(dsa_scratch_bytes(capacity), 0xcc) {}

  void step(const Inputs& x, int pos) {
    cpu_dsa(y.data(), x.q, x.k, x.v, x.iq, x.ik, x.iw,
            cache.data(), scratch.data(), pos, mtp);
  }

  void copy_row(int pos, const Session& source) {
    std::memcpy(cache.data() + pos * stride, source.cache.data(), stride);
  }

  float scale(size_t offset) const {
    float result;
    std::memcpy(&result, cache.data() + offset, sizeof(result));
    return result;
  }
};

void test_encoding(bool mtp) {
  Session s(mtp, 1);
  Inputs x;
  s.step(x, 0);
  CHECK(std::all_of(s.cache.begin(), s.cache.end(), [](uint8_t b) { return b == 0; }));
  for (float v : s.y) CHECK(v == 0);

  // Exact midpoints at zero, in the subnormal range, and around 1.0.
  const float probe[]{-0.0f, 0x1p-10f, 3 * 0x1p-10f, -0x1p-9f, 1.0625f, -1.1875f, 448};
  const uint8_t fp8[]{0x80, 0x00, 0x02, 0x81, 0x38, 0xba, 0x7e};
  std::copy_n(probe, 7, x.ik);
  std::copy_n(probe, 7, x.v);
  x.v[128] = 1.00390625f;
  x.v[129] = 1.01171875f;
  x.k[0] = std::nextafter(448.0f, 449.0f);
  x.k[128] = -224;
  s.step(x, 0);
  CHECK(std::memcmp(s.cache.data() + s.stride - 132, fp8, 7) == 0);
  CHECK(s.scale(s.stride - 4) == 1);
  if (!mtp) {
    CHECK(std::memcmp(s.cache.data() + 256, fp8, 7) == 0);
    CHECK(s.scale(512) == 2 && s.scale(516) == 0.5f);
    CHECK(s.scale(520) == 1 && s.scale(524) == 0x1p-8f);
  }
  for (int h = 0; h < 16; ++h) {
    const auto* out = s.y.data() + 256 * h;
    CHECK(out[2] == (mtp ? 3 * 0x1p-10f : 0x1p-8f));
    CHECK(out[4] == (mtp ? 1.0625f : 1.0f));
    CHECK(out[5] == (mtp ? -1.1875f : -1.25f));
    CHECK(out[6] == 448 && out[128] == 1);
    CHECK(out[129] == (mtp ? 1.015625f : 1.0f));
  }
  // The checkpoint config sets zero floors, including the indexer.
  x = {};
  x.ik[0] = 448 * 0x1p-60f;
  s.step(x, 0);
  CHECK(s.scale(s.stride - 4) == 0x1p-60f);
  CHECK(s.cache[s.stride - 132] == 0x7e);
}

void test_dense(bool mtp) {
  Session s(mtp, 2);
  Inputs x;
  x.k[0] = 1;
  x.v[0] = 2;
  s.step(x, 0);
  x = {};
  x.k[255] = -2;
  x.v[255] = 4;
  for (int h = 0; h < 16; ++h) {
    // Both logits have a large positive offset. Naive exp would overflow.
    x.q[h * 256] = 16000 + 16 * (h - 8);
    x.q[h * 256 + 255] = -8000;
  }
  s.step(x, 1);
  for (int h = 0; h < 16; ++h) {
    const double p = 1.0 / (1.0 + std::exp(8.0 - h));
    CHECK(std::abs(s.y[h * 256] - 2.0 * p) < 1e-6);
    CHECK(std::abs(s.y[h * 256 + 255] - 4.0 * (1 - p)) < 1e-6);
  }
}

void test_opposite_heads(bool mtp) {
  Session s(mtp, 2049), seed(mtp, 1);
  Inputs x;
  x.ik[0] = 1;
  seed.step(x, 0);
  for (int pos = 0; pos < 2048; ++pos) s.copy_row(pos, seed);
  // Both heads see the same dot. The signed products cancel at every key,
  // even when the last dot times the non-binary weight scale needs rounding.
  x.iq[0] = x.iq[128] = 1;
  x.iw[0] = 1;
  x.iw[1] = -1;
  x.ik[0] = 1.25f;
  x.v[0] = 2048;
  s.step(x, 2048);
  for (int h = 0; h < 16; ++h) CHECK(s.y[h * 256] == 0);
}

void test_sparse_and_rewind(bool mtp) {
  constexpr int pos = 4100;
  Session s(mtp, pos + 2), seed(mtp, 1);
  // Make a long prefix without running the entire triangular prefill.
  auto fill = [&](int first, int end, float a, float b, float c, float d, float value) {
    Inputs x;
    x.ik[0] = a;
    x.ik[1] = b;
    x.ik[2] = c;
    x.ik[127] = d;
    x.v[0] = value;
    seed.step(x, 0);
    for (int i = first; i < end; ++i) s.copy_row(i, seed);
  };
  fill(0, 2045, 4, 0, 0, 0, 0);
  fill(2045, pos, -4, 0, 1, 0, 64);
  fill(2045, 2046, -4, 0, 0, 1, 1);
  fill(2051, 2052, 0, -1, 0, 0, 2);
  fill(3000, 3001, 1.05f, 0, 0, 0, 16);
  fill(4000, 4001, 2, 0, 2, 0, 32);
  Inputs x;
  x.iq[0] = 1.03125f;
  x.iq[128 + 1] = -2;
  x.iq[2 * 128 + 2] = 0.5f;
  x.iq[3 * 128 + 127] = 1;
  x.iw[0] = 1;
  x.iw[1] = 0.5f;
  x.iw[2] = -2;
  x.iw[3] = 1;
  x.ik[127] = 3;
  x.v[0] = 4;
  const auto prefix = s.cache;
  s.step(x, pos);
  // Three keys tie for the two remaining slots after FP8 rounding.
  // ReLU precedes the signed head weights. Earlier keys must win.
  for (int h = 0; h < 16; ++h) CHECK(s.y[h * 256] == 7.0f / 2048);
  CHECK(std::memcmp(prefix.data(), s.cache.data(), pos * s.stride) == 0);
  const auto expected = s.y;
  const auto accepted = s.cache;
  Inputs draft = x;
  draft.ik[127] = 128;
  draft.v[0] = 128;
  s.step(draft, pos + 1);
  CHECK(s.y != expected);
  s.step(draft, pos);
  s.step(x, pos);
  CHECK(std::memcmp(s.y.data(), expected.data(), sizeof(expected)) == 0);
  CHECK(std::memcmp(accepted.data(), s.cache.data(), (pos + 1) * s.stride) == 0);
  std::fill_n(x.iw, 4, 0.0f);
  s.step(x, pos);
  // No forced tail. A tie across all rows selects positions 0..2047.
  CHECK(s.y[0] == 129.0f / 2048);
}

}  // namespace

int main() {
  for (bool mtp : {false, true}) {
    test_encoding(mtp);
    test_dense(mtp);
    test_opposite_heads(mtp);
    test_sparse_and_rewind(mtp);
  }
  std::puts("NemoChonk DSA CPU: PASS");
}
