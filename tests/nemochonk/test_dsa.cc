// Standalone C++20 test. No HIP headers, runtime, or checkpoint required.
#include "../../engine/model/nemochonk/dsa.h"

#include "../../engine/model/nemochonk/kernels/dsa.h"
#include "kernel_dsa_ref.h"

#include <algorithm>
#include <cfloat>
#include <numeric>
#include <random>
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

namespace kd = kernels::dsa_detail;

// Use the kernel's stopping rule, but count and emit serially. The CPU DSA
// heap and the independent float sort below use neither radix nor this rule.
std::vector<int> radix_ids(const std::vector<unsigned>& keys, unsigned k, int* passes = nullptr) {
  kd::RadixCut cut{0, keys.size() > k ? k : 0};
  unsigned mask = 0;
  for (int shift = 24; shift >= 0 && cut.need; shift -= 8) {
    if (passes) ++*passes;
    unsigned bins[256]{};
    for (auto key : keys)
      if (key && (key & mask) == cut.pivot) ++bins[(key >> shift) & 255];
    int bin = 255;
    while (bin >= 0 && bins[bin] < cut.need) cut.need -= bins[bin--];
    if (bin < 0) {
      cut = {0, 0};
      break;
    }
    cut = kd::radix_cut(cut.pivot | (unsigned(bin) << shift), bins[bin], cut.need);
    mask |= 255u << shift;
  }
  std::vector<int> ids;
  for (int i = 0; i < int(keys.size()); ++i) {
    if (keys[i] > cut.pivot) ids.push_back(i);
    else if (keys[i] && keys[i] == cut.pivot && cut.need) {
      ids.push_back(i);
      --cut.need;
    }
  }
  CHECK(ids.size() <= k);
  ids.resize(k, -1);
  return ids;
}

void test_panel_pages() {
  // A single oversized window also loses its keys when MQA overwrites panels.
  CHECK(kd::pack_window(false, true, kd::kRetainedKeys + 1));
  CHECK(!kd::pack_window(false, true, kd::kRetainedKeys));
  CHECK(!kd::pack_window(false, false, kd::kRetainedKeys + 1));
  CHECK(kd::pack_window(true, true, kd::kRetainedKeys));
  constexpr int n = 262144, pages = n / 64;
  std::vector<kernels::DsaIndexPage> data(pages);
  std::vector<int32_t> map(pages);
  std::iota(map.begin(), map.end(), 0);
  std::mt19937 rng(481);
  std::shuffle(map.begin(), map.end(), rng);
  kernels::DsaIndexPage* segments[4]{};
  for (int s = 0; s < 4; ++s) segments[s] = data.data() + 1024 * s;
  for (int p = 0; p < n; ++p) data[p >> 6].scale[p & 63] = float(p);
  for (int count : {32767, 32768, 32769, 65551, 122880, n}) {
    for (int start = 0; start < count; start += kd::kPanelWindow) {
      const int end = std::min(start + kd::kPanelWindow, count);
      CHECK(kd::retain_window(end) == (end <= kd::kRetainedKeys));
      for (int tile = start; tile < end; tile += 16) {
        const auto* pg = kd::tile_page(nullptr, segments, map.data(), tile);
        CHECK(pg == kd::tile_page(data.data(), nullptr, map.data(), tile));
        CHECK(kd::tile_page(data.data(), nullptr, nullptr, tile) == &data[tile >> 6]);
        for (int p = tile; p < std::min(tile + 16, end); ++p)
          CHECK(pg->scale[p & 63] == float(map[p >> 6] * 64 + (p & 63)));
      }
    }
  }
}

void test_radix() {
  std::mt19937 rng(927);
  for (int trial = 0; trial < 200; ++trial) {
    // Include lanes 0 and 31. A wave may contain no winners or all ties.
    const unsigned above = trial == 0 ? 0 : rng();
    const unsigned equal = trial == 0 ? ~0u : rng() & ~above;
    unsigned inclusive = 0;
    for (int lane = 0; lane < 32; ++lane) {
      inclusive += ((above >> lane) & 1) | (((equal >> lane) & 1) << 16);
      CHECK(kd::winner_prefix(above, equal, lane) == inclusive);
    }
    const int n = 1 + rng() % 4096, k = 1 + rng() % 2048;
    std::vector<float> scores(n);
    const float special[]{-INFINITY, NAN, INFINITY, -0.f, 0.f, -1.f, 1.f, -FLT_MAX};
    for (auto& s : scores) s = rng() % 3 ? special[rng() % 8] : std::bit_cast<float>(uint32_t(rng()));
    std::vector<unsigned> keys(n);
    std::transform(scores.begin(), scores.end(), keys.begin(), kd::score_key);
    CHECK(radix_ids(keys, k) == dsa_ref::select(scores.data(), n, k));
  }
  int passes = 0;
  CHECK(radix_ids({0, kd::score_key(-FLT_MAX), kd::score_key(-FLT_MAX)}, 2, &passes) ==
        std::vector<int>({1, 2}));
  CHECK(passes == 1);  // Top byte zero must not underflow into an all-ones threshold.
  passes = 0;
  CHECK(radix_ids({kd::score_key(1), kd::score_key(1.25f), kd::score_key(-1)}, 2, &passes) ==
        std::vector<int>({0, 1}));
  CHECK(passes == 1);
}

template<bool Draft>
void test_long_dsa() {
  using Row = dsa_detail::Row<Draft>;
  constexpr int max_n = 262144, pages = max_n / 64 + 1, k = dsa_detail::topk;
  std::vector<Row> rows(pages * 64), gathered(k);
  std::vector<int32_t> map(pages);
  std::iota(map.begin(), map.end(), 0);
  std::mt19937 rng(582);
  std::shuffle(map.begin(), map.end(), rng);
  void* segments[kernels::kDsaSegmentTableSlots]{};
  for (int p = 0; p < pages; p += 1024) segments[p >> 10] = rows.data() + p * 64;
  // Exercise the private overflow segment as well as ordinary segment crossings.
  segments[256] = rows.data() + max_n;
  *std::find(map.begin(), map.end(), pages - 1) = 256 << 10;
  for (int i = 0; i < max_n; ++i) {
    auto& row = dsa_detail::paged_row_mut<Draft>(rows.data(), segments, map.data(), i);
    row.index.codes[0] = 56;  // Exact ones with repeated power-of-two scales force cutoff ties.
    row.index.scale = std::ldexp(1.f, int(rng() % 12));
    if constexpr (Draft) {
      row.kv[0][0] = dsa_detail::pack_bf16(float(i % 9));
      row.kv[1][0] = dsa_detail::pack_bf16(float(i % 127));
    } else {
      row.kv[0][0] = i % 64;
      row.scales[0][0] = 1;
      row.kv[1][0] = i % 127;
      row.scales[1][0] = 1;
    }
  }
  Inputs x;
  x.iq[0] = x.iw[0] = 1;
  for (int h = 0; h < 16; ++h) x.q[h * 256] = float(h - 8);
  x.ik[0] = 4096;
  x.v[0] = 8;
  std::vector<uint8_t> scratch(dsa_scratch_bytes(max_n));
  std::array<float, 4096> expected, actual;
  dsa_detail::Work work{};
  std::iota(work.selected, work.selected + k, 0);
  for (int n : {32767, 32768, 32769, 65551, 122880, max_n}) {
    cpu_dsa(expected.data(), x.q, x.k, x.v, x.iq, x.ik, x.iw, nullptr, scratch.data(), n - 1,
            Draft, map.data(), segments);
    const auto* keys = dsa_detail::score_keys(scratch.data());
    const auto ids = radix_ids({keys, keys + n}, k);
    CHECK(std::equal(ids.begin(), ids.end(), reinterpret_cast<dsa_detail::Work*>(scratch.data())->selected));
    CHECK(ids.back() == n - 1);
    for (int splits : {1, 2, 7, 64, 128}) {
      for (int split = 0; split < splits; ++split) {
        for (int i = 0; i < k; ++i) {
          const int pos = kd::split_position(split, splits, i);
          CHECK(pos == split * 8 + (i / 8) * (splits * 8) + i % 8);
          if (pos >= k) break;
          const auto* row = kd::selected_row<Draft>(rows.data(), segments, map.data(), ids.data(), pos, k, n);
          CHECK(row == &dsa_detail::paged_row_const<Draft>(rows.data(), segments, map.data(), ids[pos]));
          CHECK(kd::selected_row<Draft>(rows.data(), nullptr, nullptr, ids.data(), pos, k, n) == rows.data() + ids[pos]);
          gathered[pos] = *row;
        }
      }
    }
    dsa_detail::attend<Draft>(actual.data(), x.q, gathered.data(), nullptr, nullptr, work, k);
    CHECK(!std::memcmp(expected.data(), actual.data(), sizeof(actual)));
    const int holes[]{-1, n, 63, 64};
    for (int i : {0, 1, 4}) CHECK(!kd::selected_row<Draft>(rows.data(), segments, map.data(), holes, i, 4, n));
    for (int i : {2, 3}) CHECK(kd::selected_row<Draft>(rows.data(), segments, map.data(), holes, i, 4, n) ==
                               &dsa_detail::paged_row_const<Draft>(rows.data(), segments, map.data(), holes[i]));
  }
}

void test_long_select_helpers() {
  namespace kd = kernels::dsa_detail;
  // Multi-workgroup split selection stays bounded and inactive below threshold or >8 queries.
  CHECK(kd::dsa_mwg_splits(1, 16383) == 1);
  CHECK(kd::dsa_mwg_splits(1, 16384) == 4);
  CHECK(kd::dsa_mwg_splits(1, 32768) == 8);
  CHECK(kd::dsa_mwg_splits(1, 65536) == 16);
  CHECK(kd::dsa_mwg_splits(1, 262144) == 40);
  CHECK(kd::dsa_mwg_splits(8, 262144) == 8);
  CHECK(kd::dsa_mwg_splits(9, 262144) == 1);
  CHECK(kd::dsa_mwg_select_bytes(1, 16383) == 0);
  const size_t mwg1 = kd::dsa_mwg_select_bytes(1, 262144, kernels::kDsaTopK);
  const size_t mwg8 = kd::dsa_mwg_select_bytes(8, 262144, kernels::kDsaTopK);
  CHECK(mwg1 > 0 && mwg8 > 0);
  // Both fit well inside the retained panel buffer (~120 MiB; each IndexPanel is 12,352 bytes).
  constexpr size_t kIndexPanelBytes = 8 * 6 * 16 * 16 + 16 * sizeof(float);
  const size_t retained_bytes = size_t(kd::kRetainedKeys / 16) * kIndexPanelBytes;
  CHECK(mwg1 <= retained_bytes && mwg8 <= retained_bytes);
  // Streaming windowed prefill fits inside the idle GDP input scratch (~99 MiB).
  const size_t stream_bytes = kd::dsa_stream_select_bytes(kd::kStreamMaxQueries, kernels::kDsaTopK, kd::kStreamWindow);
  CHECK(stream_bytes > 0 && stream_bytes <= size_t(16896) * 3072 * sizeof(uint16_t));
  const size_t stream_f16_bytes =
      kd::dsa_stream_select_bytes(kd::kStreamMaxQueries, kernels::kDsaTopK, kd::kStreamWindowF16);
  CHECK(stream_f16_bytes > 0 && stream_f16_bytes <= size_t(16896) * 3072 * sizeof(uint16_t));
  constexpr size_t kIndexPanelF16Bytes = 8 * 16 * 32 + 16 * sizeof(float);
  CHECK(size_t(kd::kRetainedKeysF16 / 16) * kIndexPanelF16Bytes <= retained_bytes);
}

}  // namespace

int main() {
  test_panel_pages();
  test_radix();
  test_long_select_helpers();
  test_long_dsa<false>();
  test_long_dsa<true>();
  for (bool mtp : {false, true}) {
    test_encoding(mtp);
    test_dense(mtp);
    test_opposite_heads(mtp);
    test_sparse_and_rewind(mtp);
  }
  std::puts("NemoChonk DSA CPU: PASS");
}
