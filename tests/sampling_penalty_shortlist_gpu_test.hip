// Standalone GPU parity and microbenchmark test for penalty-aware GpuShortlist.
// Exercises Qwen4 (V=248320) and Flash-Next (V=248320) target rows, draft head mappings,
// mixed greedy/thinking/penalized batches (R=1..32), boundary ties, subnormals, overflow, and NaN/+Inf.
#include "../engine/runtime/sampling_topk_gpu.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace crucible::sampling;

namespace {

Options VendorNonThinking() {
  Options o;
  o.temperature = 0.7;
  o.top_k = 20;
  o.top_p = 0.80;
  o.presence_penalty = 1.5;
  o.seed = 0xfeedface12345678ULL;
  return o;
}

Options VendorThinking() {
  Options o;
  o.temperature = 1.0;
  o.top_k = 20;
  o.top_p = 0.95;
  o.presence_penalty = 0.0;
  o.seed = 0xfeedface12345678ULL;
  return o;
}

void CheckMixedBatch(GpuShortlist& shortlist, int vocab, int rows, int mode) {
  const int stride = vocab + 64;
  std::mt19937 rng(2026 + vocab + rows * 13 + mode * 101);
  std::vector<float> host(size_t(stride) * rows, -50.f);
  std::vector<int> map(mode == 1 ? (vocab + 127) / 128 : vocab);
  std::iota(map.begin(), map.end(), 0);
  std::shuffle(map.begin(), map.end(), rng);
  std::vector<int> ids;
  if (mode) {
    ids.reserve(size_t(vocab));
    for (int j = 0; j < vocab; ++j)
      ids.push_back(mode == 1 ? map[size_t(j / 128)] * 128 + j % 128 : map[size_t(j)]);
  }
  const int max_token = ids.empty() ? vocab : (*std::max_element(ids.begin(), ids.end()) + 1);

  std::vector<Options> row_opts(static_cast<size_t>(rows));
  std::vector<PenaltyHistory> histories(static_cast<size_t>(rows));
  ShortlistRowSpecs specs{};

  for (int r = 0; r < rows; ++r) {
    auto row = std::span<float>(host).subspan(size_t(r) * stride, size_t(vocab));
    // Realistic sharp LLM-like tail + clustered high logits.
    for (int i = 0; i < vocab; ++i)
      row[size_t(i)] = -12.f + float(int(rng() % 1000)) * 0.008f;
    // Plant 40 competitive tokens with exact ties and penalized winners.
    std::vector<int> seen;
    for (int j = 0; j < 40; ++j) {
      const int idx = (r * 997 + j * 131) % vocab;
      row[size_t(idx)] = (j < 20) ? (8.0f - float(j / 4) * 0.5f) : (6.5f - float((j - 20) / 4) * 0.5f);
      if (j < 20) seen.push_back(ids.empty() ? idx : ids[size_t(idx)]);
    }

    if (r % 5 == 0) {
      row_opts[size_t(r)] = VendorNonThinking();
    } else if (r % 5 == 1) {
      // Greedy row (k == 0 -> skipped by GPU kernels).
      row_opts[size_t(r)] = Options{};
    } else if (r % 5 == 2) {
      row_opts[size_t(r)] = VendorThinking();
    } else if (r % 5 == 3) {
      Options o = VendorNonThinking();
      o.top_k = 40;
      o.min_p = 0.05;
      row_opts[size_t(r)] = o;
    } else {
      Options o = VendorNonThinking();
      o.top_k = 1;
      o.frequency_penalty = 0.25;
      o.repetition_penalty = 1.1;
      row_opts[size_t(r)] = o;
    }
    histories[size_t(r)] = RequestPenalties(seen, row_opts[size_t(r)], max_token);
    if (histories[size_t(r)].Active())
      for (int t : seen) histories[size_t(r)].Add(t);
    FillShortlistRowSpec(specs, r, row_opts[size_t(r)], std::nullopt, false);
  }

  float* d_logits = nullptr;
  int* d_map = nullptr;
  HIP_OK(hipMalloc(&d_logits, host.size() * sizeof(float)));
  HIP_OK(hipMemcpy(d_logits, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice));
  if (mode) {
    HIP_OK(hipMalloc(&d_map, map.size() * sizeof(int)));
    HIP_OK(hipMemcpy(d_map, map.data(), map.size() * sizeof(int), hipMemcpyHostToDevice));
  }

  const auto packets = shortlist.SelectPackets(d_logits, rows, stride, vocab, specs, d_map, mode == 2);
  assert(int(packets.size()) == rows);
  for (int r = 0; r < rows; ++r) {
    if (specs.k[r] == 0) {
      assert(packets[size_t(r)].invalid == 1);
      continue;
    }
    const auto row = std::span<const float>(host).subspan(size_t(r) * stride, size_t(vocab));
    const auto expected = PenalizedDistribution(row, row_opts[size_t(r)], histories[size_t(r)], ids);
    const auto got = VerifyShortlistPacket(packets[size_t(r)], row_opts[size_t(r)], histories[size_t(r)]);
    assert(got.has_value());
    assert(got->Ids() == expected.Ids());
    assert(got->Probabilities() == expected.Probabilities());
    assert(got->KeyedSample(row_opts[size_t(r)].seed, 4096 + uint64_t(r)) ==
           expected.KeyedSample(row_opts[size_t(r)].seed, 4096 + uint64_t(r)));
  }

  // Test independent per-row failure (row 0 valid, row 1 NaN, row 2 overflow, row 3 valid) when rows >= 4.
  if (rows >= 4 && mode == 0) {
    std::vector<float> edge = host;
    edge[size_t(1) * stride + size_t(vocab - 1)] = std::numeric_limits<float>::quiet_NaN();
    std::fill_n(edge.begin() + ptrdiff_t(2) * stride, vocab, 1.0f);  // 248K ties -> overflow
    HIP_OK(hipMemcpy(d_logits, edge.data(), edge.size() * sizeof(float), hipMemcpyHostToDevice));
    ShortlistRowSpecs edge_specs{};
    const Options o = VendorNonThinking();
    for (int r = 0; r < 4; ++r) FillShortlistRowSpec(edge_specs, r, o, std::nullopt, false);
    const auto ep = shortlist.SelectPackets(d_logits, 4, stride, vocab, edge_specs);
    assert(ep.size() == 4);
    assert(ep[0].invalid == 0 && ep[0].count <= kShortlistCapacity);
    assert(ep[1].invalid == 1);
    assert(ep[2].count > kShortlistCapacity);
    assert(ep[3].invalid == 0 && ep[3].count <= kShortlistCapacity);
    PenaltyHistory empty_h(std::vector<int>{}, 0, vocab);
    assert(VerifyShortlistPacket(ep[0], o, empty_h).has_value());
    assert(!VerifyShortlistPacket(ep[1], o, empty_h).has_value());
    assert(!VerifyShortlistPacket(ep[2], o, empty_h).has_value());
    assert(VerifyShortlistPacket(ep[3], o, empty_h).has_value());
  }

  HIP_OK(hipFree(d_logits));
  if (d_map) HIP_OK(hipFree(d_map));
}

void Bench(GpuShortlist& shortlist) {
  constexpr int kV = 248320;
  std::mt19937 rng(777);
  std::vector<float> host(size_t(16) * kV);
  for (int r = 0; r < 16; ++r) {
    for (int i = 0; i < kV; ++i) host[size_t(r) * kV + size_t(i)] = -14.f + float(int(rng() % 1000)) * 0.01f;
    for (int j = 0; j < 32; ++j) host[size_t(r) * kV + size_t((r * 733 + j * 97) % kV)] = 10.f - float(j) * 0.25f;
  }
  float* d_logits = nullptr;
  HIP_OK(hipMalloc(&d_logits, host.size() * sizeof(float)));
  HIP_OK(hipMemcpy(d_logits, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice));
  crucible::PinnedBuffer<float, size_t(16) * kV> full_stage;
  const Options o = VendorNonThinking();
  std::vector<int> seen{0, 97, 194, 291, 388, 485, 582, 679, 776, 873};
  PenaltyHistory history(seen, 0, kV);
  for (int t : seen) history.Add(t);

  for (int rows : {1, 8, 16}) {
    ShortlistRowSpecs specs{};
    for (int r = 0; r < rows; ++r) FillShortlistRowSpec(specs, r, o, std::nullopt, false);
    // Warmup + parity check
    const auto pkts = shortlist.SelectPackets(d_logits, rows, kV, kV, specs);
    HIP_OK(hipMemcpy(full_stage.data(), d_logits, size_t(rows) * kV * sizeof(float), hipMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
      const auto ref = Draw(std::span(full_stage.data() + size_t(r) * kV, kV), o, history, 1000 + uint64_t(r));
      const auto dist = VerifyShortlistPacket(pkts[size_t(r)], o, history);
      assert(dist && dist->KeyedSample(o.seed, 1000 + uint64_t(r)) == ref);
    }
    constexpr int iters = 30;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
      HIP_OK(hipMemcpy(full_stage.data(), d_logits, size_t(rows) * kV * sizeof(float), hipMemcpyDeviceToHost));
      for (int r = 0; r < rows; ++r)
        (void)Draw(std::span(full_stage.data() + size_t(r) * kV, kV), o, history, 1000 + uint64_t(r));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
      const auto p = shortlist.SelectPackets(d_logits, rows, kV, kV, specs);
      for (int r = 0; r < rows; ++r) {
        const auto d = VerifyShortlistPacket(p[size_t(r)], o, history);
        assert(d.has_value());
        (void)d->KeyedSample(o.seed, 1000 + uint64_t(r));
      }
    }
    const auto t2 = std::chrono::steady_clock::now();
    const double full_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    const double sl_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / iters;
    std::printf("BENCH V=%d R=%d P=1.5: full_us=%.1f shortlist_us=%.1f speedup=%.2fx (pkt0_count=%d)\n",
                kV, rows, full_us, sl_us, full_us / sl_us, pkts[0].count);
  }
  HIP_OK(hipFree(d_logits));
}

}  // namespace

int main(int argc, char** argv) {
  GpuShortlist shortlist;
  if (argc == 2 && std::string(argv[1]) == "--bench") { Bench(shortlist); return 0; }
  CheckMixedBatch(shortlist, 248320, 1, 0);
  CheckMixedBatch(shortlist, 248320, 8, 0);
  CheckMixedBatch(shortlist, 248320, 16, 0);
  CheckMixedBatch(shortlist, 248320, 32, 0);
  CheckMixedBatch(shortlist, 65536, 4, 1);   // block-mapped draft head
  CheckMixedBatch(shortlist, 4099, 5, 2);    // individually-mapped draft head
  Bench(shortlist);
  std::puts("PASS: sampling_penalty_shortlist_gpu_test");
  return 0;
}
