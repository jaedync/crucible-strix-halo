// SPDX-License-Identifier: Apache-2.0
// Bit parity, bounds and speed of the prefetching DSA gather against native_attend::LaunchGatherFp8Panel.
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/kernels/native_gather.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace k = crucible::nemochonk::kernels;
namespace na = crucible::nemochonk::kernels::native_attend;
namespace ng = crucible::nemochonk::kernels::native_gather;
using fixture::Buffer;

namespace {

constexpr int kDim = 4096, kPad = 64;
constexpr uint8_t kCanary = 0xa5;

struct Problem {
  std::string name;
  int queries, context, first;
  bool paged;
  std::vector<float> q;
  std::vector<k::DsaKvRow> rows;  // By position.
  std::vector<int> ids;           // [query][top k], ascending, -1 past the end.
  int count;
};

// A shared score plus noise per query gives neighbour sets that overlap like the 16K prompt probe.
Problem MakeProblem(const std::string& name, int queries, int context, int first, bool paged, float noise,
                    unsigned seed) {
  Problem p{name, queries, context, first, paged, {}, {}, {}, std::min(context, k::kDsaTopK)};
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal;
  std::vector<float> keys(size_t(context) * 256), values(size_t(context) * 256);
  for (float& x : keys) x = normal(rng);
  for (int i = 0; i < context; ++i)
    for (int c = 0; c < 256; ++c) values[size_t(i) * 256 + c] = normal(rng) * (i % 7 == 3 ? 40.f : 1.f);
  Buffer<float> dk(keys), dv(values);
  Buffer<k::DsaKvRow> packed(context);
  NK_CHECK(k::launch_dsa_pack_kv(dk.ptr, dv.ptr, packed.ptr, context, nullptr));
  p.rows = packed.Get();
  p.q.resize(size_t(queries) * kDim);
  for (int r = 0; r < queries; ++r)
    for (int h = 0; h < 16; ++h) {
      const float gain = std::ldexp(1.f, h % 4 - 1);  // Flat to peaked heads.
      const int hit = int(rng() % unsigned(std::max(1, first + r + 1)));
      for (int c = 0; c < 256; ++c)
        p.q[(size_t(r) * 16 + h) * 256 + c] = gain * (normal(rng) + (h >= 12 ? 0.5f * keys[size_t(std::min(hit, context - 1)) * 256 + c] : 0.f));
    }
  std::vector<float> base(context);
  for (float& x : base) x = normal(rng);
  p.ids.assign(size_t(queries) * p.count, -1);
  std::vector<unsigned> seeds(queries);
  for (auto& s : seeds) s = rng();
  std::vector<std::thread> pool;
  for (int w = 0; w < 16; ++w)
    pool.emplace_back([&, w] {
      for (int r = w; r < queries; r += 16) {
        std::mt19937 own(seeds[r]);
        std::normal_distribution<float> n01;
        const int visible = std::min(context, first + r + 1), take = std::min(p.count, visible);
        std::vector<std::pair<float, int>> s(visible);
        for (int i = 0; i < visible; ++i) s[i] = {-(base[i] + noise * n01(own)), i};
        if (take < visible) std::nth_element(s.begin(), s.begin() + take, s.end());
        std::vector<int> set(take);
        for (int i = 0; i < take; ++i) set[i] = s[i].second;
        std::sort(set.begin(), set.end());
        std::copy(set.begin(), set.end(), p.ids.begin() + size_t(r) * p.count);
      }
    });
  for (auto& t : pool) t.join();
  return p;
}

// The paged form of the cache: shuffled physical pages in one segment table.
struct Cache {
  Buffer<k::DsaKvRow> rows;
  Buffer<int32_t> pages;
  Buffer<void*> segments;
  explicit Cache(const Problem& p)
      : rows(size_t(1) << (k::kDsaSegShift + 6)), pages((p.context + 63) / 64), segments(1) {
    std::vector<int32_t> map(pages.n);
    std::iota(map.begin(), map.end(), 0);
    if (p.paged) std::shuffle(map.begin(), map.end(), std::mt19937(5));
    std::vector<k::DsaKvRow> host(rows.n);
    for (int i = 0; i < p.context; ++i) host[size_t(map[i >> 6]) * 64 + (i & 63)] = p.rows[i];
    NK_CHECK(hipMemcpy(rows.ptr, host.data(), host.size() * sizeof(host[0]), hipMemcpyHostToDevice));
    NK_CHECK(hipMemcpy(pages.ptr, map.data(), map.size() * 4, hipMemcpyHostToDevice));
    void* base = rows.ptr;
    NK_CHECK(hipMemcpy(segments.ptr, &base, sizeof(base), hipMemcpyHostToDevice));
  }
};

template <class Fn>
double MedianMs(Fn&& fn, int samples = 9) {
  std::vector<double> t;
  fn();
  for (int i = 0; i < samples; ++i) {
    NK_CHECK(hipDeviceSynchronize());
    const auto start = std::chrono::steady_clock::now();
    for (int j = 0; j < 4; ++j) fn();
    NK_CHECK(hipDeviceSynchronize());
    t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 4);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

// Each x <= 0 against expf, and each byte that is not a NaN against the conversion of native_attend.h.
__global__ void __launch_bounds__(256) CompareShortForms(unsigned* differ) {
  const uint32_t bits = 0x80000000u + (blockIdx.x * 256u + threadIdx.x);
  if (bits <= 0xff800000u) {
    const float x = __uint_as_float(bits);
    if (__float_as_uint(ng::detail::ExpDown(x)) != __float_as_uint(expf(x))) atomicAdd(differ, 1u);
  }
  const uint32_t byte = threadIdx.x, word = byte * 0x01010101u;
  if (blockIdx.x || (byte & 0x7f) == 0x7f) return;
  const auto got = ng::detail::ToHalves(k::dsa_detail::DsaU32x4{word, word, word, word});
  const auto want = k::dsa_detail::unpack_e4m3_16(k::dsa_detail::DsaU32x4{word, word, word, word});
  for (int i = 0; i < 16; ++i)
    if (float(got[i]) != float(want[i])) atomicAdd(differ + 1, 1u);
}

bool CheckShortForms() {
  Buffer<unsigned> differ(2);
  NK_CHECK(hipMemset(differ.ptr, 0, 2 * sizeof(unsigned)));
  CompareShortForms<<<1u << 23, 256>>>(differ.ptr);
  NK_CHECK(hipGetLastError());
  const auto bad = differ.Get();
  std::printf("EXP each x <= 0: differ=%u, BYTES: differ=%u\n", bad[0], bad[1]);
  return !bad[0] && !bad[1];
}

bool RunCase(Problem p, bool bench) {
  // Extreme scales, an empty row, a large query and unused list entries.
  std::mt19937 rng(9);
  for (int i = 0; i < p.context; i += 97) p.rows[i].scale[2] = 0x1p-70f, p.rows[i].scale[3] = 0x1p40f;
  for (int i = 0; i < p.context && i < 64; ++i) p.rows[i].scale[2] = 0x1p-80f;
  std::memset(&p.rows[p.context / 2], 0, sizeof(p.rows[0]));
  for (int c = 0; c < 256; ++c) p.q[c] *= 0x1p70f, p.q[256 + c] = 0.f;
  for (int i = 0; i < 8; ++i) p.ids[rng() % p.ids.size()] = i % 2 ? -1 : p.context + 5;

  Cache cache(p);
  Buffer<float> q(p.q);
  Buffer<int> ids(p.ids);
  const size_t partials = na::CompactWorkspaceBytes(p.queries) / sizeof(na::CompactPartial);
  const size_t cells = size_t((p.queries + 127) / 128 * 128) * kDim;
  Buffer<na::CompactPartial> want_partials(partials), got_partials(partials + kPad);
  Buffer<uint16_t> want(cells), got(cells + kPad);
  const k::DsaBatch batch = p.paged ? k::DsaBatch{p.queries, p.context, p.first, cache.pages.ptr, cache.segments.ptr}
                                    : k::DsaBatch{p.queries, p.context, p.first};
  const k::DsaKvRow* flat = p.paged ? nullptr : cache.rows.ptr;
  const auto run_old = [&] { NK_CHECK(na::LaunchGatherFp8Panel(q.ptr, flat, ids.ptr, want.ptr, 0, batch, p.count, want_partials.ptr, nullptr)); };
  const auto run_new = [&] { NK_CHECK(ng::LaunchGatherPanel(q.ptr, flat, ids.ptr, got.ptr, 0, batch, p.count, got_partials.ptr, nullptr)); };
  NK_CHECK(hipMemset(want.ptr, 0, want.n * 2));
  NK_CHECK(hipMemset(got.ptr, 0, cells * 2));
  NK_CHECK(hipMemset(got.ptr + cells, kCanary, kPad * 2));
  NK_CHECK(hipMemset(got_partials.ptr, kCanary, got_partials.n * sizeof(na::CompactPartial)));
  run_old();
  run_new();
  NK_CHECK(hipDeviceSynchronize());
  const auto a = want.Get(), b = got.Get();
  const auto pa = want_partials.Get(), pb = got_partials.Get();
  size_t cells_differ = 0, partials_differ = 0;
  for (size_t i = 0; i < cells; ++i) cells_differ += a[i] != b[i];
  for (size_t i = 0; i < partials; ++i)  // Field by field: no kernel writes the padding.
    partials_differ += std::memcmp(pa[i].numerator, pb[i].numerator, sizeof(pa[i].numerator)) != 0 ||
                       std::memcmp(&pa[i].maximum, &pb[i].maximum, sizeof(float)) != 0 ||
                       std::memcmp(&pa[i].denominator, &pb[i].denominator, sizeof(float)) != 0;
  bool canary = true;
  for (size_t i = cells; i < b.size(); ++i) canary &= b[i] == 0xa5a5;
  const auto* bytes = reinterpret_cast<const uint8_t*>(pb.data());
  for (size_t i = partials * sizeof(pb[0]); i < pb.size() * sizeof(pb[0]); ++i) canary &= bytes[i] == kCanary;
  const bool ok = !cells_differ && !partials_differ && canary;
  std::printf("CASE %s queries=%d context=%d first=%d paged=%d panel_differ=%zu partials_differ=%zu canary=%s%s\n",
              p.name.c_str(), p.queries, p.context, p.first, int(p.paged), cells_differ, partials_differ,
              canary ? "ok" : "BAD", ok ? "" : "  <-- over limit");
  if (bench) {
    const double a0 = MedianMs(run_old), b0 = MedianMs(run_new), b1 = MedianMs(run_new), a1 = MedianMs(run_old);
    std::printf("  BENCH attend=%.3f/%.3f ms ahead=%.3f/%.3f ms (%+.1f%%)\n", a0, a1, b0, b1, 100 * ((b0 + b1) / (a0 + a1) - 1));
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
  bool ok = CheckShortForms();
  ok &= RunCase(MakeProblem("first_rows", 128, 128, 0, false, 0.3f, 1), false);
  ok &= RunCase(MakeProblem("odd_count", 131, 3000, 1000, true, 0.3f, 2), false);
  ok &= RunCase(MakeProblem("sparse", 64, 16384, 16320, true, 0.3f, 3), false);
  ok &= RunCase(MakeProblem("long", 32, 32768, 32736, true, 30.f, 4), false);
  ok &= RunCase(MakeProblem("early", 512, 8192, 512, true, 0.3f, 5), bench);
  ok &= RunCase(MakeProblem("middle", 512, 8192, 7680, true, 0.3f, 6), bench);
  ok &= RunCase(MakeProblem("late", 512, 16384, 15872, true, 0.3f, 7), bench);
  std::printf(ok ? "ALL GATHER CHECKS PASSED\n" : "GATHER CHECKS FAILED\n");
  return ok ? 0 : 1;
}
