// SPDX-License-Identifier: Apache-2.0
// Parity and microbenchmark suite for the native GDP prefill scan.
#include "kernel_fixture.h"
#include "kernel_gdp_ref.h"
#include "../../engine/model/nemochonk/kernels/g64.h"
#include "../../engine/model/nemochonk/kernels/gdp.h"
#include "../../engine/model/nemochonk/kernels/native_scan_ring.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace k = crucible::nemochonk::kernels;
namespace ns = crucible::nemochonk::kernels::native_scan;
namespace r = gdp_reference;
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
    std::fprintf(stderr, "FAIL %s: invalid sizes count=%zu ref=%zu buf=%zu\n", label, count, ref.size(), got.size());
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

struct ScanTestData {
  int max_rows;
  r::Weights w;
  r::State init;
  std::vector<float> qkv_fp32;
  std::vector<uint16_t> qkv_bf16;
  std::vector<float> decay_beta;

  explicit ScanTestData(int rows) : max_rows(rows) {
    r::Random rng;
    r::Inputs in(rows, 11);
    rng.init(w, in, init);
    for (int i = 0; i < 128; ++i) in.qkv_gate[i] = (i & 1) ? -0.0f : 0.0f;
    for (int t = 0; t < std::min(rows, 16); ++t) {
      in.qkv_gate[size_t(t) * k::kGdpInput + k::kGdpChannels + 23 * 64] = -0.0f;
    }
    qkv_bf16.resize(in.qkv_gate.size());
    qkv_fp32.resize(in.qkv_gate.size());
    for (size_t i = 0; i < in.qkv_gate.size(); ++i) {
      qkv_bf16[i] = k::format::Bfloat(in.qkv_gate[i]);
      qkv_fp32[i] = k::format::Expand(qkv_bf16[i]);
    }
    decay_beta = std::move(in.decay_beta);
  }
};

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

// Lanes that count bit patterns for which the short SiLU differs from gdp_detail::silu. One launch covers 2^28 floats.
__global__ void __launch_bounds__(256) CompareSilu(uint32_t base, unsigned* differ) {
  unsigned bad = 0;
  for (uint32_t i = 0; i < 256; ++i) {
    const float x = __uint_as_float(base + ((blockIdx.x * 256u + threadIdx.x) << 8 | i));
    const float want = k::gdp_detail::silu(x);
    // Between -88.73 and -87.33 the short form gives 0. Not a finite number: not an input of the scan.
    if (!isfinite(x) || (x > -88.73f && x < -87.33f && fabsf(want) < 0x1p-119f)) continue;
    bad += __float_as_uint(want) != __float_as_uint(ns::ring_detail::QuickSilu(x));
  }
  if (bad) atomicAdd(differ, bad);
}

void CheckSilu() {
  Buffer<unsigned> differ(1);
  NK_CHECK(hipMemset(differ.ptr, 0, sizeof(unsigned)));
  for (uint32_t part = 0; part < 16; ++part) CompareSilu<<<4096, 256>>>(part << 28, differ.ptr);
  NK_CHECK(hipGetLastError());
  const unsigned bad = differ.Get()[0];
  if (bad) {
    std::fprintf(stderr, "FAIL QuickSilu differs for %u inputs\n", bad);
    std::exit(1);
  }
  std::printf("PASS QuickSilu bitwise parity for each finite float outside (-88.73, -87.33)\n");
}

void RunParity(bool include_large) {
  const int max_rows = include_large ? 8192 : 257;
  ScanTestData data(max_rows);
  Buffer<uint16_t> d_conv(data.w.filter), d_norm(data.w.norm), d_qkv16(data.qkv_bf16);
  Buffer<float> d_alog(data.w.a_log), d_bias(data.w.bias), d_qkv32(data.qkv_fp32), d_db(data.decay_beta);
  Buffer<float> d_mat(data.init.matrix.size() + 64), d_hist(data.init.history.size() + 64);
  const size_t max_fp32_out = size_t(max_rows) * k::kGdpOutput;
  const size_t max_panel_out = size_t(k::g64::PanelRows(max_rows)) * k::kGdpOutput;
  Buffer<float> d_ref_fp32(max_fp32_out + 256), d_got_fp32(max_fp32_out + 256);
  Buffer<uint16_t> d_ref_panel(max_panel_out + 256), d_got_panel(max_panel_out + 256);

  Buffer<float> d_ring(ns::ScanRing::kFloats + 256);

  const k::GdpWeights gw{d_conv.ptr, d_norm.ptr, d_alog.ptr, d_bias.ptr};
  auto reset_state = [&] {
    Poison(d_mat);
    Poison(d_hist);
    NK_CHECK(hipMemcpy(d_mat.ptr, data.init.matrix.data(), data.init.matrix.size() * sizeof(float),
                       hipMemcpyHostToDevice));
    NK_CHECK(hipMemcpy(d_hist.ptr, data.init.history.data(), data.init.history.size() * sizeof(float),
                       hipMemcpyHostToDevice));
  };

  std::vector<int> row_cases = {1, 7, 8, 9, 13, 16, 31, 44, 65, 127, 128, 129, 257};
  if (include_large) row_cases.insert(row_cases.end(), {384, 540, 1024, 4109, 8192});

  for (int rows : row_cases) {
    const k::GdpRows ref_io{d_qkv32.ptr, d_db.ptr, d_ref_fp32.ptr, k::kGdpInput, k::kGdpLogits, k::kGdpOutput, true};
    reset_state();
    Poison(d_ref_fp32);
    if (rows >= k::gdp_detail::kScanTile) {
      NK_CHECK(k::LaunchGdpParallel<false>(nullptr, rows, gw, ref_io, {d_mat.ptr, d_hist.ptr}));
    } else {
      NK_CHECK(k::LaunchGdpPrefill(nullptr, rows, gw, ref_io, {d_mat.ptr, d_hist.ptr}));
    }
    NK_CHECK(k::g64::PackInput<1536>(d_ref_fp32.ptr, d_ref_panel.ptr, rows));
    NK_CHECK(hipDeviceSynchronize());
    const auto ref_fp32 = d_ref_fp32.Get();
    const auto ref_panel = d_ref_panel.Get();
    const auto ref_mat = d_mat.Get();
    const auto ref_hist = d_hist.Get();

    const size_t fp32_n = size_t(rows) * k::kGdpOutput;
    const size_t panel_n = size_t(k::g64::PanelRows(rows)) * k::kGdpOutput;
    const size_t mat_n = data.init.matrix.size();
    const size_t hist_n = data.init.history.size();

    for (bool compact : {false, true}) {
      reset_state();
      Poison(d_got_fp32);
      const k::GdpRows got_io{compact ? reinterpret_cast<const float*>(d_qkv16.ptr) : d_qkv32.ptr,
                              d_db.ptr, d_got_fp32.ptr, k::kGdpInput, k::kGdpLogits, k::kGdpOutput, true};
      if (compact) NK_CHECK(ns::LaunchScanFp32<true>(nullptr, rows, gw, got_io, {d_mat.ptr, d_hist.ptr}));
      else NK_CHECK(ns::LaunchScanFp32<false>(nullptr, rows, gw, got_io, {d_mat.ptr, d_hist.ptr}));
      NK_CHECK(hipDeviceSynchronize());
      const std::string lbl = std::string("ScanFp32_") + (compact ? "compact" : "fp32in") + "_r" + std::to_string(rows);
      CheckBitwiseWithCanary(d_got_fp32, ref_fp32, fp32_n, lbl.c_str());
      CheckBitwiseWithCanary(d_mat, ref_mat, mat_n, (lbl + "_mat").c_str());
      CheckBitwiseWithCanary(d_hist, ref_hist, hist_n, (lbl + "_hist").c_str());

      reset_state();
      Poison(d_got_panel);
      const k::GdpRows p_io{compact ? reinterpret_cast<const float*>(d_qkv16.ptr) : d_qkv32.ptr,
                            d_db.ptr, nullptr, k::kGdpInput, k::kGdpLogits, k::kGdpOutput, true};
      if (compact) {
        NK_CHECK(ns::LaunchScanPanel<true>(nullptr, rows, gw, p_io, d_got_panel.ptr, {d_mat.ptr, d_hist.ptr}));
      } else {
        NK_CHECK(ns::LaunchScanPanel<false>(nullptr, rows, gw, p_io, d_got_panel.ptr, {d_mat.ptr, d_hist.ptr}));
      }
      NK_CHECK(hipDeviceSynchronize());
      const std::string plbl = std::string("ScanWholeHead512_") + (compact ? "compact" : "fp32in") +
                               "_panel_r" + std::to_string(rows);
      CheckBitwiseWithCanary(d_got_panel, ref_panel, panel_n, plbl.c_str());
      CheckBitwiseWithCanary(d_mat, ref_mat, mat_n, (plbl + "_mat").c_str());
      CheckBitwiseWithCanary(d_hist, ref_hist, hist_n, (plbl + "_hist").c_str());

      // The four-unit scan (with tail scan + panel tail zeroing for unaligned rows).
      reset_state();
      Poison(d_got_panel);
      Poison(d_ring);
      if (compact) {
        NK_CHECK(ns::LaunchScanRing<true>(nullptr, rows, gw, p_io, d_got_panel.ptr, {d_mat.ptr, d_hist.ptr},
                                          d_ring.ptr));
      } else {
        NK_CHECK(ns::LaunchScanRing<false>(nullptr, rows, gw, p_io, d_got_panel.ptr, {d_mat.ptr, d_hist.ptr},
                                           d_ring.ptr));
      }
      NK_CHECK(hipDeviceSynchronize());
      const std::string rlbl =
          std::string("ScanRing_") + (compact ? "compact" : "fp32in") + "_r" + std::to_string(rows);
      CheckBitwiseWithCanary(d_got_panel, ref_panel, panel_n, rlbl.c_str());
      CheckBitwiseWithCanary(d_mat, ref_mat, mat_n, (rlbl + "_mat").c_str());
      CheckBitwiseWithCanary(d_hist, ref_hist, hist_n, (rlbl + "_hist").c_str());
      CheckBitwiseWithCanary(d_ring, d_ring.Get(), ns::ScanRing::kFloats, (rlbl + "_ring").c_str());
    }
    std::printf("PASS native_scan bitwise parity rows=%d (FP32 + BF16 panel + ring + canaries)\n", rows);
  }

  // Mid-pass split parity: two-segment ScanRing with row_base (both aligned cut=496 and unaligned cut=499 on rows=540).
  if (include_large) {
    constexpr int rows = 540;
    const size_t panel_n = size_t(k::g64::PanelRows(rows)) * k::kGdpOutput;
    const size_t mat_n = data.init.matrix.size();
    const size_t hist_n = data.init.history.size();
    const k::GdpRows p_io{reinterpret_cast<const float*>(d_qkv16.ptr), d_db.ptr, nullptr,
                          k::kGdpInput, k::kGdpLogits, k::kGdpOutput, true};
    reset_state();
    Poison(d_ref_panel);
    NK_CHECK(ns::LaunchScanRing<true>(nullptr, rows, gw, p_io, d_ref_panel.ptr, {d_mat.ptr, d_hist.ptr}, d_ring.ptr));
    NK_CHECK(hipDeviceSynchronize());
    const auto full_panel = d_ref_panel.Get();
    const auto full_mat = d_mat.Get();
    const auto full_hist = d_hist.Get();

    for (int cut : {496, 499}) {
      reset_state();
      NK_CHECK(ns::LaunchScanRing<true>(nullptr, cut, gw, p_io, d_got_panel.ptr, {d_mat.ptr, d_hist.ptr}, d_ring.ptr));
      NK_CHECK(hipDeviceSynchronize());
      const auto ref_mid_mat = d_mat.Get();
      const auto ref_mid_hist = d_hist.Get();

      reset_state();
      Poison(d_got_panel);
      NK_CHECK(ns::LaunchScanRing<true>(nullptr, cut, gw, p_io, d_got_panel.ptr, {d_mat.ptr, d_hist.ptr},
                                        d_ring.ptr, 0, false));
      NK_CHECK(hipDeviceSynchronize());
      CheckBitwiseWithCanary(d_mat, ref_mid_mat, mat_n, "MidSplit_mid_mat");
      CheckBitwiseWithCanary(d_hist, ref_mid_hist, hist_n, "MidSplit_mid_hist");

      const auto tail_io = ns::detail::AdvanceGdpIo<true>(p_io, cut);
      NK_CHECK(ns::LaunchScanRing<true>(nullptr, rows - cut, gw, tail_io, d_got_panel.ptr, {d_mat.ptr, d_hist.ptr},
                                        d_ring.ptr, cut, true));
      NK_CHECK(hipDeviceSynchronize());
      CheckBitwiseWithCanary(d_got_panel, full_panel, panel_n, "MidSplit_panel");
      CheckBitwiseWithCanary(d_mat, full_mat, mat_n, "MidSplit_final_mat");
      CheckBitwiseWithCanary(d_hist, full_hist, hist_n, "MidSplit_final_hist");
      std::printf("PASS native_scan mid-pass split bitwise parity rows=%d cut=%d\n", rows, cut);
    }
  }
}

void RunBench() {
  constexpr int rows = 8192;
  ScanTestData data(rows);
  Buffer<uint16_t> d_conv(data.w.filter), d_norm(data.w.norm), d_qkv16(data.qkv_bf16);
  Buffer<float> d_alog(data.w.a_log), d_bias(data.w.bias), d_db(data.decay_beta);
  Buffer<float> d_mat(data.init.matrix), d_hist(data.init.history);
  Buffer<float> d_fp32(size_t(rows) * k::kGdpOutput);
  Buffer<uint16_t> d_panel(size_t(rows) * k::kGdpOutput);
  const k::GdpWeights gw{d_conv.ptr, d_norm.ptr, d_alog.ptr, d_bias.ptr};
  const k::GdpRows stock_io{reinterpret_cast<const float*>(d_qkv16.ptr), d_db.ptr, d_fp32.ptr,
                            k::kGdpInput, k::kGdpLogits, k::kGdpOutput, true};
  const k::GdpRows panel_io{reinterpret_cast<const float*>(d_qkv16.ptr), d_db.ptr, nullptr,
                            k::kGdpInput, k::kGdpLogits, k::kGdpOutput, true};
  const float stock_both = TimeMs([&] {
    NK_CHECK(k::LaunchGdpParallel<true>(nullptr, rows, gw, stock_io, {d_mat.ptr, d_hist.ptr}));
    NK_CHECK(k::g64::PackInput<1536>(d_fp32.ptr, d_panel.ptr, rows));
  });
  const float cand_ms = TimeMs([&] {
    NK_CHECK(ns::LaunchScanPanel<true>(nullptr, rows, gw, panel_io, d_panel.ptr, {d_mat.ptr, d_hist.ptr}));
  });
  Buffer<float> d_ring(ns::ScanRing::kFloats);
  const float ring_ms = TimeMs([&] {
    NK_CHECK(ns::LaunchScanRing<true>(nullptr, rows, gw, panel_io, d_panel.ptr, {d_mat.ptr, d_hist.ptr}, d_ring.ptr));
  });
  std::printf("MICROBENCH GDP SCAN rows=%d: stock+pack=%.3f ms (x64=%.1f), cand=%.3f ms (x64=%.1f, delta=%+.1f ms), "
              "ring=%.3f ms (x64=%.1f, delta=%+.1f ms)\n",
              rows, stock_both, stock_both * 64.f, cand_ms, cand_ms * 64.f, (cand_ms - stock_both) * 64.f, ring_ms,
              ring_ms * 64.f, (ring_ms - cand_ms) * 64.f);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--bench") bench = true;
  }
  CheckSilu();
  RunParity(true);
  if (bench) RunBench();
  NK_CHECK(hipDeviceSynchronize());
  std::printf("ALL NATIVE SCAN GPU PARITY CHECKS PASSED\n");
  return 0;
}
