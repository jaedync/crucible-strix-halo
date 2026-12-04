// CPU checks of the int8 HC quantizer and layout (engine/layers/hc_int8.h).
#include "../engine/layers/hc_int8.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <set>
#include <vector>

using namespace crucible;

namespace {

std::vector<_Float16> Fill(int n, int k, unsigned seed) {
  std::vector<_Float16> w((size_t)n * k);
  for (size_t i = 0; i < w.size(); ++i) {
    unsigned z = (unsigned)(i * 2654435761u) ^ seed;
    z ^= z >> 13;
    z *= 0x5bd1e995u;
    z ^= z >> 15;
    float v = ((z & 0xffff) / 65536.f - 0.5f) * 0.1f;
    if ((i / 64) % 7 == 3) v *= 1e-3f;  // subnormal scales
    w[i] = (_Float16)v;
  }
  for (int i = 0; i < 64; ++i) w[(size_t)2 * k + i] = 0;  // one zero group
  return w;
}

}  // namespace

int main() {
  int checks = 0;
  // Sizes of the engine sites.
  static_assert(Hc8Bytes(324, 10240, 64) == 3440640 + 336 * 160 * 2);
  static_assert(Hc8Bytes(320, 10240, 64) == 3276800 + 320 * 160 * 2);
  static_assert(Hc8Bytes(10240, 320, 32) == 3276800 + 10240 * 10 * 2);
  ++checks;

  // The tiled index is a bijection onto [0, QBytes) for a padded shape.
  {
    const int n = 37, k = 64;
    std::set<size_t> seen;
    for (int r = 0; r < (int)Hc8Tiles(n) * 16; ++r)
      for (int c = 0; c < k; ++c) seen.insert(Hc8QIndex(r, c, k));
    assert(seen.size() == Hc8QBytes(n, k) && *seen.rbegin() == Hc8QBytes(n, k) - 1);
    ++checks;
  }

  const int n = 37, k = 256, g = 64;
  const std::vector<_Float16> w = Fill(n, k, 9);
  std::vector<uint8_t> blk(Hc8Bytes(n, k, g), 0xee);
  std::vector<_Float16> wq(w.size());
  Hc8Quantize(w.data(), n, k, g, blk.data(), wq.data());
  const auto* sc = reinterpret_cast<const _Float16*>(blk.data() + Hc8ScaleOffset(n, k));

  // W' is q * s from the block, codes within [-127, 127], and every value
  // within half a step of w.
  {
    bool sub = false;
    for (int r = 0; r < n; ++r)
      for (int c = 0; c < k; ++c) {
        const int q = (int)blk[Hc8QIndex(r, c, k)] - 128;
        const _Float16 s = sc[(size_t)r * (k / g) + c / g];
        assert(q >= -127 && q <= 127);
        sub |= s != 0 && std::fabs((float)s) < 6.1035e-5f;
        const _Float16 v = Hc8Value((int8_t)q, s);
        assert(std::memcmp(&v, &wq[(size_t)r * k + c], 2) == 0);
        assert(std::fabs((float)v - (float)w[(size_t)r * k + c]) <= 0.5f * (float)s + std::fabs((float)v) * 1e-3f + 1e-7f);
      }
    assert(sub);
    checks += 3;
  }
  // The zero group: scale 0, codes 0, W' 0.
  assert(sc[2 * (k / g)] == 0 && blk[Hc8QIndex(2, 5, k)] == 128 && wq[(size_t)2 * k + 5] == 0);
  ++checks;
  // Padded rows: codes 128, scales 0.
  for (int r = n; r < (int)Hc8Tiles(n) * 16; ++r) {
    for (int c = 0; c < k; ++c) assert(blk[Hc8QIndex(r, c, k)] == 128);
    for (int j = 0; j < k / g; ++j) assert(sc[(size_t)r * (k / g) + j] == 0);
  }
  ++checks;
  // In place (wq == w, the loader's W' task) gives the same W', and a second
  // run gives the same block (determinism).
  {
    std::vector<_Float16> inplace = w;
    Hc8Quantize(inplace.data(), n, k, g, nullptr, inplace.data());
    assert(std::memcmp(inplace.data(), wq.data(), wq.size() * 2) == 0);
    std::vector<uint8_t> again(blk.size(), 0xee);
    Hc8Quantize(w.data(), n, k, g, again.data(), nullptr);
    assert(again == blk);
    checks += 2;
  }
  std::cout << "hc_int8 (legacy group-fp16): " << checks << " CPU checks PASS\n";

  // ---- Per-row symmetric INT8 + FP32 scale HC compression checks (A2-F2) ----
  {
    // 1. Exact quantization roundtrip on integer multiples of a known scale.
    constexpr int cols = 256;
    std::vector<float> row(cols);
    const float exact_scale = 0.0125f;
    for (int c = 0; c < cols; ++c) {
      const int q_true = (c % 255) - 127;  // spans [-127, 127]
      row[c] = float(q_true) * exact_scale;
    }
    std::vector<int8_t> q(cols, 0);
    const float sc = QuantizeHcRowInt8(row.data(), cols, q.data());
    assert(std::fabs(sc - exact_scale) <= 1e-7f);
    for (int c = 0; c < cols; ++c) {
      const int expected = (c % 255) - 127;
      assert(int(q[c]) == expected);
      assert(q[c] >= -127 && q[c] <= 127);
    }
    ++checks;
  }

  // 2. Zero-row safety and subnormal underflow safety.
  {
    constexpr int cols = 512;
    std::vector<float> zeros(cols, 0.0f);
    std::vector<int8_t> q(cols, 42);
    const float sc = QuantizeHcRowInt8(zeros.data(), cols, q.data());
    assert(sc == 0.0f);
    for (int8_t v : q) assert(v == 0);

    // Subnormal row whose amax / 127.0f underflows to 0.0f must not produce NaN/Inf.
    std::vector<float> tiny(cols, 1e-44f);
    const float sc_tiny = QuantizeHcRowInt8(tiny.data(), cols, q.data());
    assert(std::isfinite(sc_tiny));
    assert(sc_tiny == 0.0f);
    for (int8_t v : q) assert(v == 0);
    checks += 2;
  }

  // 3. Extreme dynamic range (very small, very large, single outlier, negative-only).
  {
    constexpr int cols = 512;
    for (float mag : {1e-35f, 1e-20f, 1e-6f, 1.0f, 1e12f, 1e35f}) {
      std::vector<float> row(cols);
      for (int c = 0; c < cols; ++c) {
        const float frac = (float((c * 37) % 255) - 127.0f) / 127.0f;
        row[c] = frac * mag;
      }
      std::vector<int8_t> q(cols, 0);
      const float sc = QuantizeHcRowInt8(row.data(), cols, q.data());
      assert(std::isfinite(sc) && sc > 0.0f);
      for (int c = 0; c < cols; ++c) {
        assert(q[c] >= -127 && q[c] <= 127);
        const float dq = float(q[c]) * sc;
        assert(std::isfinite(dq));
        assert(std::fabs(dq - row[c]) <= 0.501f * sc + std::fabs(row[c]) * 1e-5f);
      }
    }
    // Single outlier row + negative-only row.
    std::vector<float> outlier(cols, 1e-2f);
    outlier[17] = -1000.0f;
    std::vector<int8_t> q(cols, 0);
    const float sc_out = QuantizeHcRowInt8(outlier.data(), cols, q.data());
    assert(std::fabs(sc_out - (1000.0f / 127.0f)) <= 1e-4f);
    assert(q[17] == -127);
    checks += 2;
  }

  // 4. Layout descriptor, 2x compression ratio, and realistic HC GEMV accuracy
  //    (max_rel_l2 < 0.005, cosine similarity > 0.99998) across R = 1, 2, 4, 8.
  {
    constexpr int rows = 256;
    constexpr int cols = 2560;
    const size_t fp16_bytes = size_t(rows) * cols * 2;
    const size_t int8_bytes = HcInt8MatrixTotalBytes(rows, cols);
    assert(int8_bytes < fp16_bytes);
    assert(double(fp16_bytes) / double(int8_bytes) > 1.98);
    assert((HcInt8MatrixScaleOffset(rows, cols) % 256) == 0);

    // Deterministic HC weight distribution matching Crucible's HC projection range
    // (uniform body [-0.08, 0.08] with per-row scale variation across rows).
    auto next_u = [](uint64_t& s) {
      s ^= s >> 12;
      s ^= s << 25;
      s ^= s >> 27;
      return s * 0x2545f4914f6cdd1dull;
    };
    uint64_t seed = 0x123456789abcdef0ull;
    auto rand_uniform = [&](float half_width) {
      const double u = double(next_u(seed) >> 11) * (1.0 / double(1ull << 53)) - 0.5;
      return float(u * 2.0 * half_width);
    };

    std::vector<_Float16> w_fp16(size_t(rows) * cols);
    for (int o = 0; o < rows; ++o) {
      const float row_scale = 0.02f + 0.14f * float(o % 17) / 16.0f;
      for (int c = 0; c < cols; ++c) {
        w_fp16[size_t(o) * cols + c] = (_Float16)rand_uniform(row_scale);
      }
    }

    std::vector<int8_t> q_mat(HcInt8MatrixQBytes(rows, cols));
    std::vector<float> s_mat(rows);
    HcInt8QuantizeMatrix(w_fp16.data(), rows, cols, q_mat.data(), s_mat.data());

    const HcInt8Matrix mat{rows, cols, q_mat.data(), s_mat.data()};

    constexpr int max_R = 8;
    std::vector<float> x(size_t(max_R) * cols);
    for (float& v : x) v = rand_uniform(1.5f);

    std::vector<float> y_fp16(size_t(max_R) * rows, 0.0f);
    for (int r = 0; r < max_R; ++r) {
      for (int o = 0; o < rows; ++o) {
        double acc = 0.0;
        for (int c = 0; c < cols; ++c) {
          acc += double(float(w_fp16[size_t(o) * cols + c])) * double(x[size_t(r) * cols + c]);
        }
        y_fp16[size_t(r) * rows + o] = float(acc);
      }
    }

    std::vector<float> y_r8(size_t(max_R) * rows, 0.0f);
    HcInt8GemvCpuRef(mat, x.data(), max_R, cols, y_r8.data(), rows);

    double max_rel_l2 = 0.0;
    double min_cosine = 1.0;
    for (int r : {1, 2, 4, 8}) {
      std::vector<float> y_int8(size_t(r) * rows, 0.0f);
      HcInt8GemvCpuRef(mat, x.data(), r, cols, y_int8.data(), rows);
      // Row invariance: rows 0..r-1 must be bitwise identical to R=8 run.
      assert(std::memcmp(y_int8.data(), y_r8.data(), size_t(r) * rows * sizeof(float)) == 0);

      double err2 = 0.0, ref2 = 0.0, int2 = 0.0, dot = 0.0;
      for (size_t i = 0; i < size_t(r) * rows; ++i) {
        const double a = y_int8[i];
        const double b = y_fp16[i];
        err2 += (a - b) * (a - b);
        ref2 += b * b;
        int2 += a * a;
        dot += a * b;
      }
      const double rel_l2 = std::sqrt(err2) / std::sqrt(ref2);
      const double cos_sim = dot / (std::sqrt(int2) * std::sqrt(ref2));
      if (rel_l2 > max_rel_l2) max_rel_l2 = rel_l2;
      if (cos_sim < min_cosine) min_cosine = cos_sim;
    }
    assert(max_rel_l2 < 0.005);
    assert(min_cosine > 0.99998);
    checks += 3;
  }

  // W12-H2 regression: NaN and Inf weights must zero the row with scale = 0.0f without UB.
  {
    const float nan_w[4] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, 0.0f};
    int8_t q_nan[4] = {1, 2, 3, 4};
    assert(QuantizeHcRowInt8(nan_w, 4, q_nan) == 0.0f);
    for (int8_t qv : q_nan) assert(qv == 0);

    const float inf_w[4] = {1.0f, std::numeric_limits<float>::infinity(), -2.0f, 0.5f};
    int8_t q_inf[4] = {1, 2, 3, 4};
    assert(QuantizeHcRowInt8(inf_w, 4, q_inf) == 0.0f);
    for (int8_t qv : q_inf) assert(qv == 0);

    const _Float16 nan_h[4] = {_Float16(1.0f), _Float16(std::numeric_limits<float>::quiet_NaN()), _Float16(2.0f), _Float16(0.0f)};
    int8_t q_h[4] = {1, 2, 3, 4};
    assert(QuantizeHcRowInt8(nan_h, 4, q_h) == 0.0f);
    for (int8_t qv : q_h) assert(qv == 0);
    checks += 1;
  }

  // W12-M1 regression: non-multiple-of-16 width tail must not drop columns.
  {
    constexpr int cols = 20;
    std::vector<int8_t> q(cols, 1);
    float scale = 1.0f;
    std::vector<float> x(cols, 1.0f);
    float y = 0.0f;
    HcInt8Matrix mat{1, cols, q.data(), &scale};
    HcInt8GemvCpuRef(mat, x.data(), 1, cols, &y, 1);
    assert(std::fabs(y - 20.0f) < 1e-6f);
    checks += 1;
  }

  // 5. Non-512-multiple width (K = 320, matching HC `up` projection) tail path check.
  {
    constexpr int rows = 64;
    constexpr int cols = 320;
    std::vector<float> w(size_t(rows) * cols);
    for (size_t i = 0; i < w.size(); ++i) {
      w[i] = float(int((i * 19 + 7) % 255) - 127) * 0.004f;
    }
    std::vector<int8_t> q(HcInt8MatrixQBytes(rows, cols));
    std::vector<float> s(rows);
    HcInt8QuantizeMatrix(w.data(), rows, cols, q.data(), s.data());
    const HcInt8Matrix mat{rows, cols, q.data(), s.data()};

    std::vector<float> x(size_t(4) * cols);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int((i * 13) % 61) - 30) * 0.05f;
    std::vector<float> y(size_t(4) * rows, 0.0f);
    HcInt8GemvCpuRef(mat, x.data(), 4, cols, y.data(), rows);

    double err2 = 0.0, ref2 = 0.0;
    for (int r = 0; r < 4; ++r) {
      for (int o = 0; o < rows; ++o) {
        double ref = 0.0;
        for (int c = 0; c < cols; ++c) {
          ref += double(float(q[size_t(o) * cols + c]) * s[o]) * double(x[size_t(r) * cols + c]);
        }
        const double d = double(y[size_t(r) * rows + o]) - ref;
        err2 += d * d;
        ref2 += ref * ref;
      }
    }
    assert(std::sqrt(err2) / std::sqrt(ref2) < 1e-6);
    ++checks;
  }

  std::cout << "hc_int8: " << checks << " CPU checks PASS\n";
}
