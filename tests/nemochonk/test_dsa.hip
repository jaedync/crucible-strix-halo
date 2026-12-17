// Build with engine/model/nemochonk/dsa.hip and --offload-arch=gfx1151.
#include <hip/hip_runtime.h>

#include "../../engine/model/nemochonk/dsa.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace crucible::nemochonk;

namespace {

void check(hipError_t rc) {
  if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}

template <class T> struct Device {
  T* data = nullptr;
  explicit Device(size_t count) { check(hipMalloc(&data, count * sizeof(T))); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() {
    if (auto rc = hipFree(data); rc != hipSuccess) {
      std::fprintf(stderr, "hipFree: %s\n", hipGetErrorString(rc));
      std::abort();
    }
  }

  void upload(const T* src, size_t count) {
    check(hipMemcpy(data, src, count * sizeof(T), hipMemcpyHostToDevice));
  }

  void read(T* dst, size_t count, size_t offset = 0) {
    check(hipMemcpy(dst, data + offset, count * sizeof(T), hipMemcpyDeviceToHost));
  }
};

struct Inputs {
  float q[4096], k[256], v[256], iq[512], ik[128], iw[4];
};

void randomize(Inputs& x, std::mt19937& rng) {
  auto fill = [&](auto& a) {
    for (float& v : a) v = float(int(rng() % 65537) - 32768) / 16384;
  };
  fill(x.q);
  fill(x.k);
  fill(x.v);
  fill(x.iq);
  fill(x.ik);
  fill(x.iw);
}

template <bool Mtp>
void run() {
  using Row = dsa_detail::Row<Mtp>;
  constexpr int capacity = dsa_detail::max_context;
  constexpr int partial = 98309;  // 97 tiles, including a partial wave and a 17-bit position.
  constexpr size_t scratch_bytes = dsa_scratch_bytes(capacity);
  std::mt19937 rng(9281);
  std::array<Row, 71> table;
  Inputs x;
  for (auto& row : table) {
    randomize(x, rng);
    dsa_detail::store_row(row, x.k, x.v, x.ik);
  }
  // Repeating rows guarantee large tie groups at the cutoff.
  std::vector<Row> rows(capacity);
  for (auto& row : rows) row = table[rng() % table.size()];
  Device<Row> cache(capacity);
  cache.upload(rows.data(), capacity);
  Device<Inputs> input(1);
  Device<float> output(4096);
  Device<uint8_t> scratch(scratch_bytes + 64);
  check(hipMemset(scratch.data, 0xa5, scratch_bytes + 64));
  std::vector<uint8_t> cpu_scratch(scratch_bytes, 0xcc);
  std::array<float, 4096> actual{}, expected{};
  float worst = 0;

  auto step = [&](int pos) {
    input.upload(&x, 1);
    auto* d = input.data;
    gpu_dsa(output.data, d->q, d->k, d->v, d->iq, d->ik, d->iw,
            cache.data, scratch.data, pos, Mtp);
    cpu_dsa(expected.data(), x.q, x.k, x.v, x.iq, x.ik, x.iw,
            rows.data(), cpu_scratch.data(), pos, Mtp);
    output.read(actual.data(), actual.size());
    Row row;
    cache.read(&row, 1, pos);
    if (std::memcmp(&row, &rows[pos], sizeof(row))) throw std::runtime_error("DSA row bytes");
    std::array<int, 2048> ids;
    const size_t bytes = sizeof(int) * std::min(pos + 1, 2048);
    const size_t offset = offsetof(dsa_detail::Work, selected);
    scratch.read(reinterpret_cast<uint8_t*>(ids.data()), bytes, offset);
    if (std::memcmp(ids.data(), cpu_scratch.data() + offset, bytes))
      throw std::runtime_error("DSA selected positions");
    for (int i = 0; i < 4096; ++i) {
      const float diff = std::abs(expected[i] - actual[i]);
      if (!(diff <= 1e-5f)) {
        std::fprintf(stderr, "mtp=%d pos=%d y[%d]: CPU=%g GPU=%g\n",
                     int(Mtp), pos, i, expected[i], actual[i]);
        throw std::runtime_error("DSA attention parity");
      }
      worst = std::max(worst, diff);
    }
  };

  for (int pos : {0, 1, 31, 255, 2047, 2048, 4096, partial - 1, capacity - 1}) {
    randomize(x, rng);
    if (pos == 0) {
      std::fill_n(x.k, 256, 0);
      x.k[0] = std::nextafter(448.0f, 449.0f);
      std::fill_n(x.ik, 128, 0);
      x.ik[0] = 448 * 0x1p-60f;
      x.v[0] = -0.0f;
      x.v[1] = 1.01171875f;
      x.v[2] = 3 * 0x1p-10f;
      x.v[3] = 448;
    }
    step(pos);
  }
  // A negative cutoff follows an all-zero cutoff. Reusing scratch must not
  // retain the old radix prefix or assume a non-negative index score.
  std::fill_n(x.iw, 4, 0.0f);
  step(capacity - 1);
  std::fill_n(x.iw, 4, -1.0f);
  step(2049);
  const auto original = x;
  const auto previous = actual;
  randomize(x, rng);
  step(2050);
  step(2049);
  x = original;
  step(2049);
  if (std::memcmp(previous.data(), actual.data(), sizeof(previous)))
    throw std::runtime_error("DSA rewind did not reproduce output bits");

  // Equal queries with opposite weights cancel at every key. A fused
  // multiply-add on only the second product would admit the last row.
  x = {};
  x.ik[0] = 1;
  dsa_detail::store_row(rows[0], x.k, x.v, x.ik);
  std::fill_n(rows.begin() + 1, 2047, rows[0]);
  cache.upload(rows.data(), 2048);
  x.iq[0] = x.iq[128] = 1;
  x.iw[0] = 1;
  x.iw[1] = -1;
  x.ik[0] = 1.25f;
  x.v[0] = 2048;
  step(2048);
  if (actual[0] != 0) throw std::runtime_error("DSA opposite heads did not cancel");

  // Compare before replacing the random rows. A zero-filled cache would
  // hide a stray zero store. Bound the extra host memory to one page of rows.
  auto check_cache = [&] {
    constexpr int batch = 2048;
    std::vector<Row> copy(batch);
    for (int offset = 0; offset < capacity; offset += batch) {
      const int count = std::min(batch, capacity - offset);
      cache.read(copy.data(), count, offset);
      if (std::memcmp(rows.data() + offset, copy.data(), count * sizeof(Row)))
        throw std::runtime_error("DSA changed unrelated cache rows");
    }
  };
  check_cache();

  // The last row has the only positive index score. At full capacity its
  // value must contribute 2048 / 2048 even though the other rows all tie.
  x = {};
  std::fill(rows.begin(), rows.end(), Row{});
  cache.upload(rows.data(), capacity);
  x.iq[0] = x.ik[0] = x.iw[0] = 1;
  x.v[0] = 2048;
  step(capacity - 1);
  if (actual[0] != 1) throw std::runtime_error("DSA dropped the final position");

  std::array<uint8_t, 64> guard;
  scratch.read(guard.data(), guard.size(), scratch_bytes);
  for (auto b : guard) if (b != 0xa5) throw std::runtime_error("DSA scratch overrun");
  check_cache();
  std::printf("NemoChonk DSA %s: PASS capacity=%d max_abs_error=%.9g\n", Mtp ? "BF16" : "FP8", capacity, worst);
}

}  // namespace

int main() {
  try {
    run<false>();
    run<true>();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
