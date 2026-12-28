// SPDX-License-Identifier: Apache-2.0
// Parity and microbenchmark suite for native DSA prefill attend kernels (Designs D, F, E, H).
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/kernels/dsa.h"
#include "../../engine/model/nemochonk/kernels/g64.h"
#include "../../engine/model/nemochonk/kernels/native_attend.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = crucible::nemochonk::kernels;
namespace na = crucible::nemochonk::kernels::native_attend;
using fixture::Buffer;

namespace {

constexpr uint8_t kCanary = 0xa5;

template <class T>
void Poison(const Buffer<T>& buf) {
  NK_CHECK(hipMemset(buf.ptr, kCanary, buf.n * sizeof(T)));
}

template <class T>
void CheckBitwiseWithCanary(const Buffer<T>& buf, const std::vector<T>& ref, size_t count, const char* label) {
  const auto got = buf.Get();
  if (count > ref.size() || count >= got.size()) {
    std::fprintf(stderr, "FAIL %s: bad sizes count=%zu ref=%zu buf=%zu\n", label, count, ref.size(), got.size());
    std::exit(1);
  }
  if (std::memcmp(got.data(), ref.data(), count * sizeof(T)) != 0) {
    for (size_t i = 0; i < count; ++i) {
      if (std::memcmp(&got[i], &ref[i], sizeof(T)) != 0) {
        if constexpr (std::is_same_v<T, float>) {
          std::fprintf(stderr, "FAIL %s at i=%zu: got=%a (0x%08x) want=%a (0x%08x)\n", label, i, got[i],
                       std::bit_cast<uint32_t>(got[i]), ref[i], std::bit_cast<uint32_t>(ref[i]));
        } else {
          std::fprintf(stderr, "FAIL %s at i=%zu: got=0x%04x want=0x%04x\n", label, i, unsigned(got[i]),
                       unsigned(ref[i]));
        }
        std::exit(1);
      }
    }
  }
  const auto* bytes = reinterpret_cast<const uint8_t*>(got.data());
  for (size_t i = count * sizeof(T); i < got.size() * sizeof(T); ++i) {
    if (bytes[i] != kCanary) {
      std::fprintf(stderr, "FAIL %s canary overrun at byte %zu (got=0x%02x)\n", label, i, unsigned(bytes[i]));
      std::exit(1);
    }
  }
}

template <class Fn>
float TimeMs(Fn&& fn, int iters = 6) {
  fn();
  NK_CHECK(hipDeviceSynchronize());
  hipEvent_t t0, t1;
  NK_CHECK(hipEventCreate(&t0));
  NK_CHECK(hipEventCreate(&t1));
  std::vector<float> times;
  for (int i = 0; i < iters; ++i) {
    NK_CHECK(hipEventRecord(t0, nullptr));
    fn();
    NK_CHECK(hipEventRecord(t1, nullptr));
    NK_CHECK(hipEventSynchronize(t1));
    float ms = 0.f;
    NK_CHECK(hipEventElapsedTime(&ms, t0, t1));
    times.push_back(ms);
  }
  NK_CHECK(hipEventDestroy(t0));
  NK_CHECK(hipEventDestroy(t1));
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

void CheckSignedZeroEdgeCase() {
  // Explicitly verify stock merge vs MergeCompact on:
  // (1) both splits have numerator == -0.0f (adding 0.0f residual flips -0.0f -> +0.0f),
  // (2) tiny negative numerator underflowing to -0.0f after division by huge denominator,
  // (3) exact cancellation +1.0f + (-1.0f),
  // (4) empty split (maximum == -inf, denominator == 0).
  constexpr int qn = 8;
  std::vector<k::dsa_detail::Partial> stock_p(qn * 16 * 2);
  std::vector<na::CompactPartial> comp_p(qn * 16 * 2);
  std::mt19937 rng(42);
  for (int i = 0; i < qn * 16 * 2; ++i) {
    auto& sp = stock_p[i];
    auto& cp = comp_p[i];
    std::memset(&sp, 0, sizeof(sp));
    std::memset(&cp, 0, sizeof(cp));
    const int s = i & 1;
    sp.maximum = cp.maximum = (i / 2 == 3 && s == 1) ? -INFINITY : (s ? -1.25f : 0.5f);
    sp.denominator = cp.denominator = (i / 2 == 3 && s == 1) ? 0.0f : (i / 2 == 1 ? 0x1p30f : 3.5f);
    sp.denom_error = 0.0f;
    for (int d = 0; d < 256; ++d) {
      float v = 0.0f;
      if (i / 2 == 0) v = -0.0f;                             // both splits -0.0f
      else if (i / 2 == 1) v = s ? -0.0f : -0x1p-120f;       // underflow to -0.0f after div by 2^30
      else if (i / 2 == 2) v = s ? -1.0f : 1.0f;             // cancellation
      else v = (int(rng() % 2001) - 1000) * 0x1p-8f;
      sp.numerator[d] = cp.numerator[d] = v;
      sp.residual[d] = 0.0f;
    }
  }
  Buffer<k::dsa_detail::Partial> d_sp(stock_p);
  Buffer<na::CompactPartial> d_cp(comp_p);
  Buffer<float> d_ref(qn * 4096 + 256), d_got(qn * 4096 + 256);
  Buffer<uint16_t> d_ref_panel(128 * 4096 + 256), d_got_panel(128 * 4096 + 256);

  Poison(d_ref);
  Poison(d_got);
  k::dsa_detail::merge<><<<qn * 16, 256>>>(d_sp.ptr, d_ref.ptr, nullptr, 2);
  NK_CHECK(hipGetLastError());
  NK_CHECK(na::LaunchMergeCompactFp32(d_cp.ptr, d_got.ptr, qn, nullptr));
  NK_CHECK(hipDeviceSynchronize());
  const auto ref_fp32 = d_ref.Get();
  CheckBitwiseWithCanary(d_got, ref_fp32, qn * 4096, "MergeCompact_signed_zero_fp32");

  // Also test MergeCompact panel output vs PackInput<4096, true>.
  Poison(d_ref_panel);
  Poison(d_got_panel);
  NK_CHECK((k::g64::PackInput<4096, true>(d_ref.ptr, d_ref_panel.ptr, qn)));
  NK_CHECK(hipMemset(d_got_panel.ptr, 0, 128 * 4096 * sizeof(uint16_t)));
  NK_CHECK(na::LaunchMergeCompactPanel(d_cp.ptr, d_got_panel.ptr, qn, 0, nullptr));
  NK_CHECK(hipDeviceSynchronize());
  CheckBitwiseWithCanary(d_got_panel, d_ref_panel.Get(), 128 * 4096, "MergeCompact_signed_zero_panel");
  std::printf("PASS MergeCompact signed-zero & underflow edge cases (FP32 + BF16 panel)\n");
}

void CheckEndToEndParity() {
  constexpr int ctx = 2048, k_use = 2048;
  std::mt19937 rng(1337);
  std::vector<k::DsaKvRow> kv_host(ctx);
  for (int p = 0; p < ctx; ++p) {
    for (int d = 0; d < 256; ++d) {
      kv_host[p].k[d] = k::dsa_detail::encode((int(rng() % 513) - 256) * 0.25f);
      kv_host[p].v[d] = k::dsa_detail::encode((int(rng() % 513) - 256) * 0.25f);
    }
    for (int g = 0; g < 4; ++g) kv_host[p].scale[g] = std::ldexp(1.0f, int(rng() % 7) - 9);
  }
  Buffer<k::DsaKvRow> d_kv(kv_host);

  constexpr int max_q = 1024;
  std::vector<float> q_host(size_t(max_q) * 4096);
  for (float& x : q_host) x = k::format::Expand(k::format::Bfloat((int(rng() % 4097) - 2048) * 0x1p-10f));
  std::vector<int> ids_host(size_t(max_q) * k_use);
  for (int r = 0; r < max_q; ++r) {
    for (int i = 0; i < k_use; ++i) ids_host[size_t(r) * k_use + i] = int(rng() % ctx);
  }
  Buffer<float> d_q(q_host);
  Buffer<int> d_ids(ids_host);

  Buffer<k::dsa_detail::Partial> d_stock_ws(size_t(max_q) * 16 * 2);
  Buffer<na::CompactPartial> d_comp_ws(size_t(max_q) * 16 * 2);
  Buffer<float> d_ref_fp32(size_t(max_q) * 4096 + 256), d_got_fp32(size_t(max_q) * 4096 + 256);
  Buffer<uint16_t> d_ref_panel(size_t(k::g64::PanelRows(max_q)) * 4096 + 256);
  Buffer<uint16_t> d_got_panel(size_t(k::g64::PanelRows(max_q)) * 4096 + 256);

  // Test rows 1, 16, 31, 127, 128, 129, 257, 1024 for Design D (FP32 output) and Design D+F (BF16 panel).
  for (int rows : {1, 16, 31, 127, 128, 129, 257, 1024}) {
    const k::DsaBatch batch{rows, ctx, ctx - rows};
    Poison(d_ref_fp32);
    Poison(d_got_fp32);
    NK_CHECK(k::launch_dsa_gather_fp8(d_q.ptr, d_kv.ptr, d_ids.ptr, d_ref_fp32.ptr, batch, k_use, d_stock_ws.ptr,
                                      nullptr));
    NK_CHECK(na::LaunchGatherFp8Compact(d_q.ptr, d_kv.ptr, d_ids.ptr, d_got_fp32.ptr, batch, k_use, d_comp_ws.ptr,
                                         nullptr));
    NK_CHECK(hipDeviceSynchronize());
    const auto ref_fp32 = d_ref_fp32.Get();
    CheckBitwiseWithCanary(d_got_fp32, ref_fp32, size_t(rows) * 4096,
                           ("GatherCompact_fp32_r" + std::to_string(rows)).c_str());

    if (rows % 128 == 0) {
      // Also test multi-batch tiled writes with non-zero row_base (e.g. 128 + rest) + MQA panel for first 128!
      Poison(d_ref_panel);
      Poison(d_got_panel);
      NK_CHECK((k::g64::PackInput<4096, true>(d_ref_fp32.ptr, d_ref_panel.ptr, rows)));
      NK_CHECK(na::LaunchGatherFp8Panel(d_q.ptr, d_kv.ptr, d_ids.ptr, d_got_panel.ptr, 0, batch, k_use, d_comp_ws.ptr,
                                        nullptr));
      NK_CHECK(hipDeviceSynchronize());
      CheckBitwiseWithCanary(d_got_panel, d_ref_panel.Get(), size_t(rows) * 4096,
                             ("GatherCompact_panel_r" + std::to_string(rows)).c_str());
    }
    std::printf("PASS native_attend GatherCompact rows=%d (bitwise + canaries)\n", rows);
  }

  // Test 8192-row chunked panel (first 128 via MQA panel, remaining 8064 via GatherFp8Panel in 1024-row batches).
  {
    constexpr int total_rows = 8192;
    Buffer<float> d_ref8k(size_t(total_rows) * 4096 + 256);
    Buffer<uint16_t> d_ref8k_panel(size_t(total_rows) * 4096 + 256);
    Buffer<uint16_t> d_got8k_panel(size_t(total_rows) * 4096 + 256);
    Poison(d_ref8k_panel);
    Poison(d_got8k_panel);

    // Rows 0..127 via MQA<true, DsaKvRow>
    const k::DsaBatch b0{128, ctx, 0};
    NK_CHECK((k::launch_dsa_mqa<true, k::DsaKvRow>(d_q.ptr, d_kv.ptr, d_ids.ptr, d_ref8k.ptr, nullptr, b0, k_use, 2,
                                                   d_stock_ws.ptr, d_stock_ws.n * sizeof(k::dsa_detail::Partial),
                                                   nullptr)));
    NK_CHECK(na::LaunchMqaPanel(d_q.ptr, d_kv.ptr, d_ids.ptr, d_got8k_panel.ptr, 0, b0, k_use, d_stock_ws.ptr, nullptr));

    // Rows 128..8191 via GatherFp8 in 1024-query batches (reusing d_q/d_ids cyclically per 1024)
    for (int r = 128; r < total_rows;) {
      const int step = std::min(1024, total_rows - r);
      const k::DsaBatch br{step, ctx, std::min(r, ctx - step)};
      NK_CHECK(k::launch_dsa_gather_fp8(d_q.ptr, d_kv.ptr, d_ids.ptr, d_ref8k.ptr + size_t(r) * 4096, br, k_use,
                                        d_stock_ws.ptr, nullptr));
      NK_CHECK(na::LaunchGatherFp8Panel(d_q.ptr, d_kv.ptr, d_ids.ptr, d_got8k_panel.ptr, r, br, k_use, d_comp_ws.ptr,
                                        nullptr));
      r += step;
    }
    NK_CHECK((k::g64::PackInput<4096, true>(d_ref8k.ptr, d_ref8k_panel.ptr, total_rows)));
    NK_CHECK(hipDeviceSynchronize());
    CheckBitwiseWithCanary(d_got8k_panel, d_ref8k_panel.Get(), size_t(total_rows) * 4096, "AttendNative_8192_panel");
    std::printf("PASS native_attend 8192-row MQA(0..127)+GatherFp8Panel(128..8191) bitwise + canaries\n");
  }

  // Unaligned boundary test: pos=5 -> first=123 (MQA writes 0..122, GatherFp8Panel writes 123..127).
  {
    constexpr int rows = 128;
    Buffer<float> d_ref_u(rows * 4096 + 256);
    Buffer<uint16_t> d_ref_up(rows * 4096 + 256), d_got_up(rows * 4096 + 256);
    Poison(d_ref_up);
    Poison(d_got_up);
    const k::DsaBatch b0{123, ctx, 5}, b1{5, ctx, 128};
    NK_CHECK((k::launch_dsa_mqa<true, k::DsaKvRow>(d_q.ptr, d_kv.ptr, d_ids.ptr, d_ref_u.ptr, nullptr, b0, k_use, 2,
                                                   d_stock_ws.ptr, d_stock_ws.n * sizeof(k::dsa_detail::Partial),
                                                   nullptr)));
    NK_CHECK(k::launch_dsa_gather_fp8(d_q.ptr + 123 * 4096, d_kv.ptr, d_ids.ptr + size_t(123) * k_use,
                                      d_ref_u.ptr + 123 * 4096, b1, k_use, d_stock_ws.ptr, nullptr));
    NK_CHECK((k::g64::PackInput<4096, true>(d_ref_u.ptr, d_ref_up.ptr, rows)));
    NK_CHECK(na::LaunchMqaPanel(d_q.ptr, d_kv.ptr, d_ids.ptr, d_got_up.ptr, 0, b0, k_use, d_stock_ws.ptr, nullptr));
    NK_CHECK(na::LaunchGatherFp8Panel(d_q.ptr + 123 * 4096, d_kv.ptr, d_ids.ptr + size_t(123) * k_use, d_got_up.ptr,
                                      123, b1, k_use, d_comp_ws.ptr, nullptr));
    NK_CHECK(hipDeviceSynchronize());
    CheckBitwiseWithCanary(d_got_up, d_ref_up.Get(), rows * 4096, "AttendNative_unaligned_first123_panel");
    std::printf("PASS native_attend unaligned first=123 (pos=5, m=128) bitwise + canaries\n");
  }

  // Unaligned tail zero-padding canaries for LaunchZeroAttendPanelTail on m = 65, 127, 129, 540.
  for (int rows : {65, 127, 129, 540}) {
    const int padded = k::g64::PanelRows(rows);
    Buffer<float> d_ref_u(size_t(rows) * 4096 + 256);
    Buffer<uint16_t> d_ref_up(size_t(padded) * 4096 + 256);
    Buffer<uint16_t> d_got_up(size_t(padded) * 4096 + 256);
    Poison(d_ref_up);
    Poison(d_got_up);
    const k::DsaBatch batch{rows, ctx, ctx - rows};
    NK_CHECK(k::launch_dsa_gather_fp8(d_q.ptr, d_kv.ptr, d_ids.ptr, d_ref_u.ptr, batch, k_use, d_stock_ws.ptr,
                                      nullptr));
    NK_CHECK((k::g64::PackInput<4096, true>(d_ref_u.ptr, d_ref_up.ptr, rows)));
    NK_CHECK(na::LaunchGatherFp8Panel(d_q.ptr, d_kv.ptr, d_ids.ptr, d_got_up.ptr, 0, batch, k_use, d_comp_ws.ptr,
                                      nullptr));
    NK_CHECK(na::LaunchZeroAttendPanelTail(d_got_up.ptr, rows, nullptr));
    NK_CHECK(hipDeviceSynchronize());
    CheckBitwiseWithCanary(d_got_up, d_ref_up.Get(), size_t(padded) * 4096,
                           ("ZeroAttendPanelTail_r" + std::to_string(rows)).c_str());
    // Verify split MQA (0..122) + GatherFp8Panel (123..539) + LaunchZeroAttendPanelTail on m = 540.
    if (rows == 540) {
      Poison(d_ref_up);
      Poison(d_got_up);
      const k::DsaBatch b0{123, ctx, 5}, b1{rows - 123, ctx, 128};
      NK_CHECK((k::launch_dsa_mqa<true, k::DsaKvRow>(d_q.ptr, d_kv.ptr, d_ids.ptr, d_ref_u.ptr, nullptr, b0, k_use, 2,
                                                     d_stock_ws.ptr, d_stock_ws.n * sizeof(k::dsa_detail::Partial),
                                                     nullptr)));
      NK_CHECK(k::launch_dsa_gather_fp8(d_q.ptr + size_t(123) * 4096, d_kv.ptr, d_ids.ptr + size_t(123) * k_use,
                                        d_ref_u.ptr + size_t(123) * 4096, b1, k_use, d_stock_ws.ptr, nullptr));
      NK_CHECK((k::g64::PackInput<4096, true>(d_ref_u.ptr, d_ref_up.ptr, rows)));
      NK_CHECK(na::LaunchMqaPanel(d_q.ptr, d_kv.ptr, d_ids.ptr, d_got_up.ptr, 0, b0, k_use, d_stock_ws.ptr, nullptr));
      NK_CHECK(na::LaunchGatherFp8Panel(d_q.ptr + size_t(123) * 4096, d_kv.ptr, d_ids.ptr + size_t(123) * k_use,
                                        d_got_up.ptr, 123, b1, k_use, d_comp_ws.ptr, nullptr));
      NK_CHECK(na::LaunchZeroAttendPanelTail(d_got_up.ptr, rows, nullptr));
      NK_CHECK(hipDeviceSynchronize());
      CheckBitwiseWithCanary(d_got_up, d_ref_up.Get(), size_t(padded) * 4096,
                             "ZeroAttendPanelTail_split_first123_r540");
    }
    std::printf("PASS native_attend LaunchZeroAttendPanelTail rows=%d padded=%d (bitwise + canaries)\n", rows, padded);
  }

  // Design H (Class K): verify Pow2Scale=true accuracy against MQA on normal and extreme scales.
  {
    const k::DsaBatch b{16, ctx, ctx - 16};
    Buffer<float> d_mqa(16 * 4096 + 256), d_p2(16 * 4096 + 256);
    Poison(d_mqa);
    Poison(d_p2);
    NK_CHECK((k::launch_dsa_mqa<true, k::DsaKvRow>(d_q.ptr, d_kv.ptr, d_ids.ptr, d_mqa.ptr, nullptr, b, k_use, 2,
                                                   d_stock_ws.ptr, d_stock_ws.n * sizeof(k::dsa_detail::Partial),
                                                   nullptr)));
    NK_CHECK(na::LaunchGatherFp8Compact<true>(d_q.ptr, d_kv.ptr, d_ids.ptr, d_p2.ptr, b, k_use, d_comp_ws.ptr, nullptr));
    NK_CHECK(hipDeviceSynchronize());
    const auto mqa = d_mqa.Get(), p2 = d_p2.Get();
    float max_diff = 0.0f;
    for (int i = 0; i < 16 * 4096; ++i) {
      if (!std::isfinite(p2[i])) {
        std::fprintf(stderr, "FAIL Pow2Scale nonfinite at %d\n", i);
        std::exit(1);
      }
      max_diff = std::max(max_diff, std::abs(p2[i] - mqa[i]));
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(p2.data());
    for (size_t i = size_t(16) * 4096 * sizeof(float); i < p2.size() * sizeof(float); ++i) {
      if (bytes[i] != kCanary) {
        std::fprintf(stderr, "FAIL Pow2Scale canary overrun at %zu\n", i);
        std::exit(1);
      }
    }
    if (max_diff > 2e-3f) {
      std::fprintf(stderr, "FAIL Pow2Scale vs MQA max_diff=%g\n", max_diff);
      std::exit(1);
    }
    std::printf("PASS native_attend Design H Pow2Scale vs MQA max_diff=%.3e (rows=16 + canaries)\n", max_diff);
  }
}

void RunBench() {
  constexpr int ctx = 16384, k_use = 2048, total_rows = 8192;
  std::mt19937 rng(99);
  std::vector<k::DsaKvRow> kv_host(ctx);
  for (int p = 0; p < ctx; ++p) {
    for (int d = 0; d < 256; ++d) {
      kv_host[p].k[d] = k::dsa_detail::encode((int(rng() % 257) - 128) * 0.25f);
      kv_host[p].v[d] = k::dsa_detail::encode((int(rng() % 257) - 128) * 0.25f);
    }
    for (int g = 0; g < 4; ++g) kv_host[p].scale[g] = 0.0625f;
  }
  std::vector<float> q_host(size_t(total_rows) * 4096);
  for (size_t i = 0; i < 4096 * 64; ++i) q_host[i] = k::format::Expand(k::format::Bfloat((int(rng() % 2049) - 1024) * 0x1p-10f));
  for (int r = 64; r < total_rows; ++r)
    std::copy_n(q_host.data() + size_t(r % 64) * 4096, 4096, q_host.data() + size_t(r) * 4096);
  std::vector<int> ids_host(size_t(1024) * k_use);
  for (int r = 0; r < 1024; ++r) {
    for (int i = 0; i < k_use; ++i) ids_host[size_t(r) * k_use + i] = (i * 7 + r * 3) % ctx;
  }
  Buffer<k::DsaKvRow> d_kv(kv_host);
  Buffer<float> d_q(q_host), d_out(size_t(total_rows) * 4096);
  Buffer<int> d_ids(ids_host);
  Buffer<k::dsa_detail::Partial> d_stock_ws(size_t(1024) * 16 * 2);
  Buffer<na::CompactPartial> d_comp_ws(size_t(1024) * 16 * 2);
  Buffer<uint16_t> d_panel(size_t(total_rows) * 4096);

  auto bench_stock = [&](int bq) {
    return TimeMs([&] {
      for (int r = 0; r < total_rows; r += bq) {
        const k::DsaBatch b{bq, ctx, 8192 + r};
        NK_CHECK(k::launch_dsa_gather_fp8(d_q.ptr + size_t(r) * 4096, d_kv.ptr, d_ids.ptr,
                                          d_out.ptr + size_t(r) * 4096, b, k_use, d_stock_ws.ptr, nullptr));
      }
      NK_CHECK((k::g64::PackInput<4096, true>(d_out.ptr, d_panel.ptr, total_rows)));
    }, 4);
  };
  auto bench_d = [&](int bq) {
    return TimeMs([&] {
      for (int r = 0; r < total_rows; r += bq) {
        const k::DsaBatch b{bq, ctx, 8192 + r};
        NK_CHECK(na::LaunchGatherFp8Compact(d_q.ptr + size_t(r) * 4096, d_kv.ptr, d_ids.ptr,
                                             d_out.ptr + size_t(r) * 4096, b, k_use, d_comp_ws.ptr, nullptr));
      }
      NK_CHECK((k::g64::PackInput<4096, true>(d_out.ptr, d_panel.ptr, total_rows)));
    }, 4);
  };
  auto bench_df = [&](int bq) {
    return TimeMs([&] {
      for (int r = 0; r < total_rows; r += bq) {
        const k::DsaBatch b{bq, ctx, 8192 + r};
        NK_CHECK(na::LaunchGatherFp8Panel(d_q.ptr + size_t(r) * 4096, d_kv.ptr, d_ids.ptr, d_panel.ptr, r, b, k_use,
                                           d_comp_ws.ptr, nullptr));
      }
    }, 4);
  };

  const float s256 = bench_stock(256);
  const float d256 = bench_d(256);
  const float df256 = bench_df(256);
  const float df512 = bench_df(512);
  const float df1024 = bench_df(1024);
  std::printf("\n=== MICROBENCH DSA GATHER+MERGE+PACK rows=%d ctx=%d (x16 for 8 layers x 16K) ===\n", total_rows, ctx);
  std::printf("  stock gather+merge+Pack4096 (q=256):  %6.3f ms (x16 = %6.1f ms)\n", s256, s256 * 16.f);
  std::printf("  Design D compact + Pack4096 (q=256):  %6.3f ms (x16 = %6.1f ms, delta = %+6.1f ms)\n",
              d256, d256 * 16.f, (d256 - s256) * 16.f);
  std::printf("  Design D+F panel merge      (q=256):  %6.3f ms (x16 = %6.1f ms, delta = %+6.1f ms)\n",
              df256, df256 * 16.f, (df256 - s256) * 16.f);
  std::printf("  Design D+F+E panel merge    (q=512):  %6.3f ms (x16 = %6.1f ms, delta = %+6.1f ms)\n",
              df512, df512 * 16.f, (df512 - s256) * 16.f);
  std::printf("  Design D+F+E panel merge    (q=1024): %6.3f ms (x16 = %6.1f ms, delta = %+6.1f ms)\n",
              df1024, df1024 * 16.f, (df1024 - s256) * 16.f);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--bench") bench = true;
  }
  CheckSignedZeroEdgeCase();
  CheckEndToEndParity();
  if (bench) RunBench();
  NK_CHECK(hipDeviceSynchronize());
  std::printf("ALL NATIVE ATTEND GPU PARITY CHECKS PASSED\n");
  return 0;
}
