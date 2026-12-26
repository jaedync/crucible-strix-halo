// SPDX-License-Identifier: Apache-2.0
// Row selection of the native prefill DSA path: the causal score panel and the register-resident
// select must give the same ID lists as the kernels of dsa.h, bit for bit.
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/kernels/native_select.h"
#include "../../engine/model/nemochonk/kernels/native_select_stream.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

namespace k = crucible::nemochonk::kernels;
namespace ns = crucible::nemochonk::kernels::native_select;
using fixture::Buffer;

namespace {

constexpr int kPad = 64;
constexpr uint8_t kCanary = 0xa5;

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

// The load of the select must stay inside its row. Each row ends at a page without read access, so a load
// past the row stops the test here on the host. The ID checks cannot see such a load.
bool CheckLoadBounds() {
  constexpr int kMaxRow = 1030;
  const size_t page = size_t(sysconf(_SC_PAGESIZE)), room = (kMaxRow * sizeof(float) / page + 1) * page;
  void* map = mmap(nullptr, room + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (map == MAP_FAILED) return false;
  char* end = static_cast<char*>(map) + room;
  bool ok = mprotect(end, page, PROT_NONE) == 0;
  volatile unsigned sink = 0;  // Keeps the load of all four lanes.
  for (int n = 1; n <= kMaxRow && ok; ++n) {
    float* row = reinterpret_cast<float*>(end) - n;
    for (int i = 0; i < n; ++i) row[i] = float(i + 1);
    for (int p = 0; p < kMaxRow + 8; p += 4) {
      const auto raw = ns::detail::LoadScores(row, p, n);
      sink = raw[0] ^ raw[1] ^ raw[2] ^ raw[3];
      for (int z = 0; z < 4 && p + z < n; ++z) {
        const unsigned bits = raw[z];
        float got;
        __builtin_memcpy(&got, &bits, 4);
        ok &= got == float(p + z + 1);
      }
    }
  }
  munmap(map, room + page);
  std::printf("CASE load_bounds rows=1..%d %s\n", kMaxRow, ok ? "inside the row" : "WRONG  <-- over limit");
  return ok;
}

enum class Scores { kPlain, kTies, kSomeInvalid, kFewValid };

bool CheckSelect(int queries, int context, int first, Scores kind, bool bench = false) {
  std::mt19937 rng(100 + int(kind));
  std::normal_distribution<float> normal;
  std::vector<float> host(size_t(queries) * context);
  for (float& x : host) {
    x = normal(rng);
    if (kind == Scores::kTies) x = std::round(x * 2.f) / 2.f;
    if (kind == Scores::kSomeInvalid && rng() % 4 == 0) x = rng() % 2 ? NAN : -INFINITY;
    if (kind == Scores::kFewValid && rng() % 8) x = NAN;
  }
  Buffer<float> scores(host);
  Buffer<int> want(size_t(queries) * k::kDsaTopK), got(size_t(queries) * k::kDsaTopK + kPad);
  NK_CHECK(hipMemset(got.ptr, kCanary, got.n * sizeof(int)));
  const k::DsaBatch batch{queries, context, first};
  NK_CHECK(k::launch_dsa_select(scores.ptr, want.ptr, batch, k::kDsaTopK, nullptr));
  NK_CHECK(ns::LaunchSelect(scores.ptr, got.ptr, batch, k::kDsaTopK, nullptr));
  NK_CHECK(hipDeviceSynchronize());
  const auto a = want.Get(), b = got.Get();
  bool ok = std::equal(a.begin(), a.end(), b.begin());
  for (size_t i = a.size(); i < b.size(); ++i) ok &= unsigned(b[i]) == 0xa5a5a5a5u;
  std::printf("CASE select queries=%d context=%d first=%d kind=%d IDs %s\n", queries, context, first, int(kind),
              ok ? "identical" : "DIFFER  <-- over limit");
  if (bench) {
    const double old_ms = MedianMs([&] { NK_CHECK(k::launch_dsa_select(scores.ptr, want.ptr, batch, k::kDsaTopK, nullptr)); });
    const double new_ms = MedianMs([&] { NK_CHECK(ns::LaunchSelect(scores.ptr, got.ptr, batch, k::kDsaTopK, nullptr)); });
    std::printf("  BENCH select_ids=%.3f ms SelectRow=%.3f ms (%+.1f%%)\n", old_ms, new_ms, 100 * (new_ms / old_ms - 1));
  }
  return ok;
}

// The causal score panel must select the same rows as the full panel, for each batch of a pass.
bool CheckCausalScores(int context) {
  constexpr int kPass = 1536, kBatch = 512;
  const int first = context - kPass;
  std::mt19937 rng(11);
  const auto finite = [&] {
    const auto b = uint8_t(rng());
    return (b & 0x7f) == 0x7f ? uint8_t(b ^ 1) : b;
  };
  std::vector<k::DsaIndexPage> pages((context + 63) / 64);
  for (auto& page : pages) {
    for (auto& row : page.k)
      for (auto& b : row) b = finite();
    for (float& s : page.scale) s = std::ldexp(1.f, -8 + int(rng() % 3));
  }
  std::vector<k::DsaIndexQuery> queries(kPass);
  for (auto& query : queries) {
    for (auto& row : query.q)
      for (auto& b : row) b = finite();
    for (float& w : query.weight) w = std::ldexp(float(int(rng() % 2001) - 1000), -20);
  }
  Buffer<k::DsaIndexPage> d_pages(pages);
  Buffer<k::DsaIndexQuery> d_queries(queries);
  Buffer<float> scores(size_t(kBatch) * context);
  Buffer<int> ids(size_t(kBatch) * k::kDsaTopK);
  Buffer<k::dsa_detail::IndexPanelF16> panels(k::dsa_panel_scratch_panels(context, kBatch));
  bool ok = true;
  std::vector<std::vector<int>> want;
  for (const bool causal : {false, true})
    for (int r = 0; r < kPass; r += kBatch) {
      k::DsaBatch batch{kBatch, context, first + r};
      if (causal) {
        NK_CHECK(ns::LaunchCausalScores(d_queries.ptr + r, d_pages.ptr, scores.ptr, batch, panels.ptr, r == 0, nullptr));
        batch = ns::CausalBatch(batch);
        NK_CHECK(ns::LaunchSelect(scores.ptr, ids.ptr, batch, k::kDsaTopK, nullptr));
      } else {
        NK_CHECK(k::launch_dsa_panel_scores_f16(d_queries.ptr + r, d_pages.ptr, scores.ptr, batch, panels.ptr, r == 0, nullptr));
        NK_CHECK(k::launch_dsa_select(scores.ptr, ids.ptr, batch, k::kDsaTopK, nullptr));
      }
      NK_CHECK(hipDeviceSynchronize());
      if (causal) ok &= ids.Get() == want[size_t(r / kBatch)];
      else want.push_back(ids.Get());
    }
  std::printf("CASE causal_scores context=%d passes=%d IDs %s\n", context, kPass / kBatch, ok ? "identical" : "DIFFER  <-- over limit");
  return ok;
}

enum class StreamCase { kRandom, kHeavyTies, kForceOverflow, kForceOverflowReverse, kZeroWeights };

bool CheckFilteredStreamCase(int queries, int context, int first, StreamCase kind, bool bench = false) {
  namespace nss = crucible::nemochonk::kernels::native_select_stream;
  std::mt19937 rng(700 + context + queries + int(kind) * 31);
  const auto finite = [&] {
    const auto b = uint8_t(rng());
    return (b & 0x7f) == 0x7f ? uint8_t(b ^ 1) : b;
  };
  const int num_wins = (context + k::dsa_detail::kStreamWindowF16 - 1) / k::dsa_detail::kStreamWindowF16;
  std::vector<k::DsaIndexPage> pages((context + 63) / 64);
  for (size_t pi = 0; pi < pages.size(); ++pi) {
    auto& page = pages[pi];
    const int win = int((pi * 64) / k::dsa_detail::kStreamWindowF16);
    for (int s = 0; s < 64; ++s) {
      for (int d = 0; d < 128; ++d) {
        if (kind == StreamCase::kHeavyTies) page.k[s][d] = uint8_t(((d + s) % 3) ? 0x38 : 0x30);
        else if (kind == StreamCase::kForceOverflow) page.k[s][d] = uint8_t(0x38);
        else if (kind == StreamCase::kForceOverflowReverse) page.k[s][d] = uint8_t((d == 0 && (s & 1)) ? 0x39 : 0x38);
        else page.k[s][d] = finite();
      }
      if (kind == StreamCase::kHeavyTies) page.scale[s] = 1.0f;
      else if (kind == StreamCase::kForceOverflow) page.scale[s] = std::ldexp(1.f, win * 3 - 8);
      else if (kind == StreamCase::kForceOverflowReverse)
        page.scale[s] = std::ldexp(1.f, (num_wins - 1 - win) * 3 - 8);
      else page.scale[s] = std::ldexp(1.f, -8 + int(rng() % 4));
    }
  }
  std::vector<k::DsaIndexQuery> q_host(queries);
  for (auto& query : q_host) {
    for (auto& row : query.q)
      for (auto& b : row) {
        if (kind == StreamCase::kHeavyTies || kind == StreamCase::kForceOverflow ||
            kind == StreamCase::kForceOverflowReverse)
          b = uint8_t(0x38);
        else b = finite();
      }
    for (float& w : query.weight) {
      if (kind == StreamCase::kZeroWeights) w = 0.0f;
      else if (kind == StreamCase::kForceOverflow || kind == StreamCase::kForceOverflowReverse) w = 1.0f;
      else w = std::ldexp(float(int(rng() % 2001) - 1000), -18);
    }
  }
  Buffer<k::DsaIndexPage> d_pages(pages);
  Buffer<k::DsaIndexQuery> d_queries(q_host);
  const int win = k::dsa_detail::kStreamWindowF16;
  const size_t panel_count = k::dsa_panel_scratch_panels(context, queries, win);
  Buffer<k::dsa_detail::IndexPanelF16> d_panels(panel_count);
  Buffer<k::dsa_detail::IndexPanelF16> d_retained(size_t(k::dsa_detail::kRetainedKeysF16 / 16));
  const size_t cand_scratch_bytes = nss::FilteredStreamScratchBytes(queries, k::kDsaTopK, win);
  const size_t ref_scratch_bytes =
      std::max(cand_scratch_bytes, k::dsa_detail::dsa_stream_select_bytes(queries, k::kDsaTopK, win));
  Buffer<uint8_t> d_ref_scratch(ref_scratch_bytes), d_cand_scratch(cand_scratch_bytes);
  NK_CHECK(hipMemset(d_ref_scratch.ptr, 0, ref_scratch_bytes));
  NK_CHECK(hipMemset(d_cand_scratch.ptr, 0, cand_scratch_bytes));

  const k::DsaBatch batch{queries, context, first};
  int* ref_ids_ptr = nullptr;
  int* cand_ids_ptr = nullptr;
  NK_CHECK(k::launch_dsa_panel_select_f16(d_queries.ptr, d_pages.ptr, batch, k::kDsaTopK, d_panels.ptr, true,
                                          d_ref_scratch.ptr, ref_scratch_bytes, &ref_ids_ptr, nullptr, win,
                                          d_retained.ptr));
  NK_CHECK(nss::LaunchPanelSelectFilteredF16(d_queries.ptr, d_pages.ptr, batch, k::kDsaTopK, d_panels.ptr, true,
                                             d_cand_scratch.ptr, cand_scratch_bytes, &cand_ids_ptr, nullptr, win,
                                             d_retained.ptr));
  NK_CHECK(hipDeviceSynchronize());

  std::vector<int> ref_ids(size_t(queries) * k::kDsaTopK), cand_ids(size_t(queries) * k::kDsaTopK);
  NK_CHECK(hipMemcpy(ref_ids.data(), ref_ids_ptr, ref_ids.size() * sizeof(int), hipMemcpyDeviceToHost));
  NK_CHECK(hipMemcpy(cand_ids.data(), cand_ids_ptr, cand_ids.size() * sizeof(int), hipMemcpyDeviceToHost));
  bool ok = (ref_ids == cand_ids);
  if (!ok) {
    for (size_t i = 0; i < ref_ids.size(); ++i) {
      if (ref_ids[i] != cand_ids[i]) {
        std::fprintf(stderr, "DIFF filtered_stream q=%d ctx=%d first=%d kind=%d at row=%zu idx=%zu got=%d want=%d\n",
                     queries, context, first, int(kind), i / k::kDsaTopK, i % k::kDsaTopK, cand_ids[i], ref_ids[i]);
        break;
      }
    }
  }
  std::printf("CASE filtered_stream q=%d ctx=%d first=%d kind=%d IDs %s\n", queries, context, first, int(kind),
              ok ? "identical" : "DIFFER  <-- over limit");
  if (bench) {
    const double old_ms = MedianMs([&] {
      NK_CHECK(k::launch_dsa_panel_select_f16(d_queries.ptr, d_pages.ptr, batch, k::kDsaTopK, d_panels.ptr, false,
                                              d_ref_scratch.ptr, ref_scratch_bytes, &ref_ids_ptr, nullptr, win,
                                              d_retained.ptr));
    });
    const double new_ms = MedianMs([&] {
      NK_CHECK(nss::LaunchPanelSelectFilteredF16(d_queries.ptr, d_pages.ptr, batch, k::kDsaTopK, d_panels.ptr, false,
                                                 d_cand_scratch.ptr, cand_scratch_bytes, &cand_ids_ptr, nullptr, win,
                                                 d_retained.ptr));
    });
    std::printf("  BENCH ctx=%d q=%d stock_stream=%.3f ms filtered_stream=%.3f ms (%+.1f%%)\n",
                context, queries, old_ms, new_ms, 100.0 * (new_ms / old_ms - 1.0));
  }
  return ok;
}

bool CheckRetainedPackOnEmptyScan() {
  namespace nss = crucible::nemochonk::kernels::native_select_stream;
  constexpr int context = 33324;
  constexpr int queries = 13;
  std::mt19937 rng(913);
  const auto finite = [&] {
    const auto b = uint8_t(rng());
    return (b & 0x7f) == 0x7f ? uint8_t(b ^ 1) : b;
  };
  std::vector<k::DsaIndexPage> pages((context + 63) / 64);
  for (auto& page : pages) {
    for (int s = 0; s < 64; ++s) {
      for (int d = 0; d < 128; ++d) page.k[s][d] = finite();
      page.scale[s] = std::ldexp(1.f, -8 + int(rng() % 4));
    }
  }
  std::vector<k::DsaIndexQuery> q_host(queries);
  for (auto& query : q_host) {
    for (auto& row : query.q)
      for (auto& b : row) b = finite();
    for (float& w : query.weight) w = std::ldexp(float(int(rng() % 2001) - 1000), -18);
  }
  Buffer<k::DsaIndexPage> d_pages(pages);
  Buffer<k::DsaIndexQuery> d_queries(q_host);
  const int win = k::dsa_detail::kStreamWindowF16;
  const size_t panel_count = k::dsa_panel_scratch_panels(context, queries, win);
  const size_t retain_panels = size_t(k::dsa_detail::kRetainedKeysF16 / 16);
  Buffer<k::dsa_detail::IndexPanelF16> d_panels(panel_count);
  Buffer<k::dsa_detail::IndexPanelF16> d_ret_ref(retain_panels), d_ret_cand(retain_panels);
  NK_CHECK(hipMemset(d_ret_ref.ptr, 0xa5, retain_panels * sizeof(k::dsa_detail::IndexPanelF16)));
  NK_CHECK(hipMemset(d_ret_cand.ptr, 0xa5, retain_panels * sizeof(k::dsa_detail::IndexPanelF16)));
  const size_t scratch_bytes = nss::FilteredStreamScratchBytes(queries, k::kDsaTopK, win);
  Buffer<uint8_t> d_ref_scratch(scratch_bytes), d_cand_scratch(scratch_bytes);
  NK_CHECK(hipMemset(d_ref_scratch.ptr, 0, scratch_bytes));
  NK_CHECK(hipMemset(d_cand_scratch.ptr, 0, scratch_bytes));

  // Step 1: scan_end == 0 (queries=1, first=-1) with pack_keys=true must still populate retained keys.
  const k::DsaBatch empty_batch{1, context, -1};
  int* ref_ids_ptr = nullptr;
  int* cand_ids_ptr = nullptr;
  NK_CHECK(k::launch_dsa_panel_select_f16(d_queries.ptr, d_pages.ptr, empty_batch, k::kDsaTopK, d_panels.ptr, true,
                                          d_ref_scratch.ptr, scratch_bytes, &ref_ids_ptr, nullptr, win,
                                          d_ret_ref.ptr));
  NK_CHECK(nss::LaunchPanelSelectFilteredF16(d_queries.ptr, d_pages.ptr, empty_batch, k::kDsaTopK, d_panels.ptr, true,
                                             d_cand_scratch.ptr, scratch_bytes, &cand_ids_ptr, nullptr, win,
                                             d_ret_cand.ptr));
  // Step 2: reuse retained keys with pack_keys=false and compare output IDs bitwise.
  const k::DsaBatch next_batch{queries, context, 32784};
  NK_CHECK(k::launch_dsa_panel_select_f16(d_queries.ptr, d_pages.ptr, next_batch, k::kDsaTopK, d_panels.ptr, false,
                                          d_ref_scratch.ptr, scratch_bytes, &ref_ids_ptr, nullptr, win,
                                          d_ret_ref.ptr));
  NK_CHECK(nss::LaunchPanelSelectFilteredF16(d_queries.ptr, d_pages.ptr, next_batch, k::kDsaTopK, d_panels.ptr, false,
                                             d_cand_scratch.ptr, scratch_bytes, &cand_ids_ptr, nullptr, win,
                                             d_ret_cand.ptr));
  NK_CHECK(hipDeviceSynchronize());
  std::vector<int> ref_ids(size_t(queries) * k::kDsaTopK), cand_ids(size_t(queries) * k::kDsaTopK);
  NK_CHECK(hipMemcpy(ref_ids.data(), ref_ids_ptr, ref_ids.size() * sizeof(int), hipMemcpyDeviceToHost));
  NK_CHECK(hipMemcpy(cand_ids.data(), cand_ids_ptr, cand_ids.size() * sizeof(int), hipMemcpyDeviceToHost));
  const bool ok = (ref_ids == cand_ids);
  std::printf("CASE retained_pack_empty_scan ctx=%d IDs %s\n", context, ok ? "identical" : "DIFFER  <-- over limit");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
  bool ok = CheckLoadBounds();
  for (int context : {8192, 5001, 3000}) ok &= CheckCausalScores(context);
  for (const auto kind : {Scores::kPlain, Scores::kTies, Scores::kSomeInvalid, Scores::kFewValid}) {
    ok &= CheckSelect(40, 4100, 4060, kind);
    ok &= CheckSelect(33, 16381, 16300, kind);
    // The last query sees the last score of a row whose length is not a multiple of 4.
    ok &= CheckSelect(33, 16381, 16348, kind);
    ok &= CheckSelect(3, 1365, 1362, kind);
    ok &= CheckSelect(9, 32768, 32760, kind);
    ok &= CheckSelect(70, 5000, 0, kind);
  }
  ok &= CheckSelect(512, 8192, 7680, Scores::kPlain, bench);
  ok &= CheckSelect(512, 16384, 15872, Scores::kPlain, bench);
  for (const auto kind : {StreamCase::kRandom, StreamCase::kHeavyTies, StreamCase::kForceOverflow,
                          StreamCase::kForceOverflowReverse, StreamCase::kZeroWeights}) {
    ok &= CheckFilteredStreamCase(13, 33324, 32784, kind);
    ok &= CheckFilteredStreamCase(44, 49152, 49108, kind);
    ok &= CheckFilteredStreamCase(129, 65536, 65407, kind);
  }
  ok &= CheckRetainedPackOnEmptyScan();
  ok &= CheckFilteredStreamCase(1, 32769, 32768, StreamCase::kRandom);
  ok &= CheckFilteredStreamCase(512, 32768, 32256, StreamCase::kRandom, bench);
  ok &= CheckFilteredStreamCase(512, 65536, 65024, StreamCase::kRandom, bench);
  ok &= CheckFilteredStreamCase(512, 131072, 130560, StreamCase::kRandom, bench);
  ok &= CheckFilteredStreamCase(1024, 32768, 31744, StreamCase::kRandom, bench);
  ok &= CheckFilteredStreamCase(1024, 131072, 130048, StreamCase::kRandom, bench);
  ok &= CheckFilteredStreamCase(700, 65536, 64836, StreamCase::kHeavyTies);
  ok &= CheckFilteredStreamCase(700, 49152, 48452, StreamCase::kForceOverflow);
  ok &= CheckFilteredStreamCase(700, 49152, 48452, StreamCase::kForceOverflowReverse);
  ok &= CheckFilteredStreamCase(129, 98304, 98175, StreamCase::kForceOverflow);
  ok &= CheckFilteredStreamCase(129, 98304, 98175, StreamCase::kForceOverflowReverse);
  std::printf(ok ? "ALL SELECT CHECKS PASSED\n" : "SELECT CHECKS FAILED\n");
  return ok ? 0 : 1;
}
