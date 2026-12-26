// SPDX-License-Identifier: Apache-2.0
// Bitwise parity of the bank-aware 256-row tile product with g64::TileProduct, for each output kind.
// --bench also times both kernels on the shapes of a prompt pass.
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/kernels/native_tile.h"
#include "../../engine/model/nemochonk/pass_wait.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace k = crucible::nemochonk::kernels;
namespace nt = crucible::nemochonk::kernels::native_tile;
using fixture::Buffer;

namespace {
std::vector<uint16_t> Values(size_t count, uint32_t seed) {
  std::vector<uint16_t> out(count);
  for (auto& v : out) {
    seed = seed * 1664525u + 1013904223u;
    v = k::format::Bfloat((int(seed >> 20) - 2048) * 0x1p-11f);
  }
  return out;
}

template <class T>
void Same(const Buffer<T>& want, const Buffer<T>& got, const std::string& label) {
  const auto a = want.Get(), b = got.Get();
  if (!std::memcmp(a.data(), b.data(), a.size() * sizeof(T))) return;
  size_t at = 0;
  while (!std::memcmp(&a[at], &b[at], sizeof(T))) ++at;
  std::fprintf(stderr, "FAIL %s: first difference at %zu of %zu\n", label.c_str(), at, a.size());
  std::exit(1);
}

// Compare whole buffers. Both start from the same poison, so a write past the last row is a difference.
template <class T, class Want, class Got>
void Check(const std::string& label, size_t count, Want want, Got got) {
  Buffer<T> a(count + 512), b(count + 512);
  NK_CHECK(hipMemset(a.ptr, 0xa5, a.n * sizeof(T)));
  NK_CHECK(hipMemset(b.ptr, 0xa5, b.n * sizeof(T)));
  NK_CHECK(want(a.ptr));
  NK_CHECK(got(b.ptr));
  NK_CHECK(hipDeviceSynchronize());
  Same(a, b, label);
}

void Parity() {
  constexpr int n = 512, max_k = 1536, max_rows = 4096;
  Buffer<uint16_t> x(Values(size_t(max_rows) * max_k, 0x12345678u)), w(Values(size_t(n) * max_k, 0x9e3779b9u));
  for (int kk : {768, max_k}) for (int rows : {1, 16, 31, 127, 128, 129, 257, 384, 512, 513, max_rows}) {
    const std::string tag = " k=" + std::to_string(kk) + " rows=" + std::to_string(rows);
    const size_t count = size_t(rows) * n;
    Check<uint16_t>("bf16" + tag, count,
        [&](uint16_t* y) { return k::g64::MultiplyTiles<256, true, true>(x.ptr, w.ptr, y, n, kk, rows); },
        [&](uint16_t* y) { return nt::Launch<nt::Out::kBf16>(x.ptr, w.ptr, y, n, kk, rows); });
    Check<float>("rounded" + tag, count,
        [&](float* y) { return k::g64::MultiplyTiles<256, true>(x.ptr, w.ptr, y, n, kk, rows); },
        [&](float* y) { return nt::Launch<nt::Out::kRounded>(x.ptr, w.ptr, y, n, kk, rows); });
    Check<float>("float" + tag, count,
        [&](float* y) { return k::g64::MultiplyTiles<256, false>(x.ptr, w.ptr, y, n, kk, rows); },
        [&](float* y) { return nt::Launch<nt::Out::kFloat>(x.ptr, w.ptr, y, n, kk, rows); });
  }
  std::puts("PASS bf16, rounded and float output");
}

void AttentionParity() {
  constexpr int max_rows = 1024, q = 4096, side = 256;
  Buffer<uint16_t> x(Values(size_t(max_rows) * 3072, 7u)), w(Values(size_t(4608) * 3072, 11u));
  for (int rows : {65, 128, 200, 512, 700, max_rows}) {
    const size_t kv = size_t(rows) * q, vv = kv + size_t(rows) * side;
    Check<float>("attention rows=" + std::to_string(rows), vv + size_t(rows) * side,
        [&](float* y) { return k::g64::MultiplyAttention(x.ptr, w.ptr, y, y + kv, y + vv, rows); },
        [&](float* y) { return nt::MultiplyAttention(x.ptr, w.ptr, y, y + kv, y + vv, rows); });
  }
  std::puts("PASS attention output");
}

void ActivatedAndDownGateParity() {
  constexpr int max_rows = 1024, kk = 3072;
  Buffer<uint16_t> x(Values(size_t(max_rows) * kk, 19u)), w_act(Values(size_t(4096) * kk, 23u));
  Buffer<uint16_t> act(k::linear::kActivationCount), dense_act(k::linear::kActivationCount);
  NK_CHECK(k::linear::InitActivationTable(act.ptr, dense_act.ptr));
  for (int rows : {128, 129, 256, 257, 384, 385, 512, 513, max_rows}) {
    const int padded = k::g64::PanelRows(rows);
    const size_t count = size_t(padded) * 4096;
    Check<uint16_t>("activated_panel rows=" + std::to_string(rows), count,
        [&](uint16_t* y) { return k::g64::MultiplyTiles<128, true>(x.ptr, w_act.ptr, y, 4096, kk, rows, dense_act.ptr); },
        [&](uint16_t* y) { return nt::MultiplyActivatedPanel(x.ptr, w_act.ptr, y, 4096, kk, rows, dense_act.ptr); });
  }
  Buffer<uint16_t> w_dg(Values(size_t(1280) * kk, 29u));
  for (int rows : {65, 128, 256, 257, 512, 700, max_rows}) {
    const size_t down_n = size_t(rows) * 768, gate_n = size_t(rows) * 512;
    Check<float>("down_gate rows=" + std::to_string(rows), down_n + gate_n,
        [&](float* y) {
          const auto s = k::g64::MultiplyTiles<256, false>(x.ptr, w_dg.ptr, y, 768, kk, rows);
          if (s != hipSuccess) return s;
          return k::g64::MultiplyTiles<256, false>(x.ptr, w_dg.ptr + size_t(768) * kk, y + down_n, 512, kk, rows);
        },
        [&](float* y) { return nt::MultiplyDownGate(x.ptr, w_dg.ptr, y, y + down_n, rows); });
  }
  std::puts("PASS activated panel and down+gate output");
}

// The wait after a long pass sleeps, and it returns only when the device is done. Other waits return at once.
void PassWaitCheck() {
  constexpr int n = 4096, kk = 3072, rows = 8192;
  Buffer<uint16_t> x(Values(size_t(rows) * kk, 1u)), w(Values(size_t(n) * kk, 2u)), y(size_t(rows) * n);
  crucible::nemochonk::PassWait<crucible::nemochonk::StreamEvent> wait;
  NK_CHECK(hipDeviceSynchronize());
  for (int i = 0; i < 8; ++i) NK_CHECK(nt::Launch<nt::Out::kBf16>(x.ptr, w.ptr, y.ptr, n, kk, rows));
  const long decode = wait.Sleep();
  const bool busy = hipStreamQuery(nullptr) == hipErrorNotReady;
  wait.Begin(true);
  const long pass = wait.Sleep();
  const bool done = hipStreamQuery(nullptr) == hipSuccess;
  const long again = wait.Sleep();
  if (decode || !busy || !pass || !done || again) {
    std::fprintf(stderr, "FAIL pass wait: %ld %d %ld %d %ld\n", decode, busy, pass, done, again);
    std::exit(1);
  }
  std::puts("PASS pass wait");
}

double Time(const std::function<hipError_t()>& run) {
  std::vector<double> ms;
  for (int i = 0; i < 9; ++i) {
    hipEvent_t a, b;
    float t = 0;
    NK_CHECK(hipEventCreate(&a));
    NK_CHECK(hipEventCreate(&b));
    NK_CHECK(hipEventRecord(a));
    for (int j = 0; j < 4; ++j) NK_CHECK(run());
    NK_CHECK(hipEventRecord(b));
    NK_CHECK(hipEventSynchronize(b));
    NK_CHECK(hipEventElapsedTime(&t, a, b));
    NK_CHECK(hipEventDestroy(a));
    NK_CHECK(hipEventDestroy(b));
    if (i) ms.push_back(t / 4);
  }
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

void Bench() {
  constexpr int rows = 8192;
  Buffer<uint16_t> x(Values(size_t(rows) * 12288, 3u)), w(Values(size_t(18432) * 3072, 5u));
  Buffer<float> y(size_t(rows) * 18432);
  auto* y16 = reinterpret_cast<uint16_t*>(y.ptr);
  auto show = [&](const char* name, int n, int kk, auto stock, auto wide) {
    const double a = Time(stock), b = Time(wide), a2 = Time(stock), b2 = Time(wide);
    const double tf = 2e-9 * rows * n * kk, sa = (a + a2) / 2, sb = (b + b2) / 2;
    std::printf("%-10s %5d x %5d  stock %7.3f ms %5.2f TFLOP/s   wide %7.3f ms %5.2f TFLOP/s  %+5.2f%%\n", name, n, kk,
                sa, tf / sa, sb, tf / sb, 100 * (sb / sa - 1));
  };
  struct Shape { const char* name; int n, k; };
  for (Shape s : {Shape{"gdp_out", 3072, 1536}, {"moe_up", 3072, 768}, {"shared_w2", 3072, 4096}, {"dense_w2", 3072, 12288}})
    show(s.name, s.n, s.k,
        [&] { return s.k <= 3072 ? k::g64::MultiplyTiles<128, true, true>(x.ptr, w.ptr, y16, s.n, s.k, rows)
                                 : k::g64::MultiplyTiles<256, true, true>(x.ptr, w.ptr, y16, s.n, s.k, rows); },
        [&] { return nt::Launch<nt::Out::kBf16>(x.ptr, w.ptr, y16, s.n, s.k, rows); });
  for (Shape s : {Shape{"moe_down", 768, 3072}, {"moe_gate", 512, 3072}})
    show(s.name, s.n, s.k,
        [&] { return k::g64::MultiplyTiles<128, false>(x.ptr, w.ptr, y.ptr, s.n, s.k, rows); },
        [&] { return nt::Launch<nt::Out::kFloat>(x.ptr, w.ptr, y.ptr, s.n, s.k, rows); });
  float *key = y.ptr + size_t(rows) * 4096, *value = key + size_t(rows) * 256;
  show("dsa_qkv", 4608, 3072, [&] { return k::g64::MultiplyAttention(x.ptr, w.ptr, y.ptr, key, value, rows); },
       [&] { return nt::MultiplyAttention(x.ptr, w.ptr, y.ptr, key, value, rows); });
  Buffer<uint16_t> act(k::linear::kActivationCount), dense_act(k::linear::kActivationCount);
  NK_CHECK(k::linear::InitActivationTable(act.ptr, dense_act.ptr));
  for (Shape s : {Shape{"shared_w1", 4096, 3072}, {"dense_w1", 12288, 3072}})
    show(s.name, s.n, s.k,
        [&] { return k::g64::MultiplyTiles<128, true>(x.ptr, w.ptr, y16, s.n, s.k, rows, dense_act.ptr); },
        [&] { return nt::MultiplyActivatedPanel(x.ptr, w.ptr, y16, s.n, s.k, rows, dense_act.ptr); });
  show("down_gate", 1280, 3072,
      [&] {
        const auto st = k::g64::MultiplyTiles<128, false>(x.ptr, w.ptr, y.ptr, 768, 3072, rows);
        return st != hipSuccess ? st : k::g64::MultiplyTiles<128, false>(x.ptr, w.ptr + size_t(768) * 3072, y.ptr + size_t(rows) * 768, 512, 3072, rows);
      },
      [&] { return nt::MultiplyDownGate(x.ptr, w.ptr, y.ptr, y.ptr + size_t(rows) * 768, rows); });
}
}  // namespace

int main(int argc, char** argv) {
  Parity();
  AttentionParity();
  ActivatedAndDownGateParity();
  PassWaitCheck();
  if (argc > 1 && std::string(argv[1]) == "--bench") Bench();
  std::puts("ALL NATIVE TILE CHECKS PASSED");
  return 0;
}
