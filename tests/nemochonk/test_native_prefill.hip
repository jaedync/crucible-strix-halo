// SPDX-License-Identifier: Apache-2.0
// Standalone gfx1151 GPU parity test for native lossless BF16 Huffman and MXFP8 TileProduct prefill.
#include "huffman_fixture.h"
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/kernels/native_prefill.h"
#include "../../engine/model/nemochonk/weights.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace crucible::nemochonk::kernels;
namespace np = crucible::nemochonk::kernels::native_prefill;
using fixture::Buffer;

namespace {

template <class T>
void Poison(const Buffer<T>& buf) {
  NK_CHECK(hipMemset(buf.ptr, 0xa5, buf.n * sizeof(T)));
}

template <class T>
void CheckBitwiseWithCanary(const Buffer<T>& out, const std::vector<T>& ref, size_t count, const char* label) {
  const auto got = out.Get();
  assert(count <= ref.size() && count < got.size());
  if (std::memcmp(got.data(), ref.data(), count * sizeof(T)) != 0) {
    for (size_t i = 0; i < count; ++i) {
      if (std::memcmp(&got[i], &ref[i], sizeof(T)) != 0) {
        if constexpr (std::is_same_v<T, float>) {
          std::fprintf(stderr, "FAIL %s at i=%zu: got=%a (0x%08x) expected=%a (0x%08x)\n", label, i,
                       got[i], std::bit_cast<uint32_t>(got[i]), ref[i], std::bit_cast<uint32_t>(ref[i]));
        } else {
          std::fprintf(stderr, "FAIL %s at i=%zu: got=0x%04x expected=0x%04x\n", label, i,
                       unsigned(got[i]), unsigned(ref[i]));
        }
        std::exit(1);
      }
    }
  }
  const auto* bytes = reinterpret_cast<const uint8_t*>(got.data());
  for (size_t i = count * sizeof(T); i < got.size() * sizeof(T); ++i) {
    if (bytes[i] != 0xa5) {
      std::fprintf(stderr, "FAIL %s canary overrun at byte %zu (got=0x%02x)\n", label, i, unsigned(bytes[i]));
      std::exit(1);
    }
  }
}

struct PackedMx8 {
  Buffer<uint8_t> codes;
  Buffer<uint8_t> scales;
  Buffer<uint16_t> bf16_prepared;
  Mx8Matrix view{};

  PackedMx8(int n, int k, bool striped, uint32_t seed)
      : codes(size_t(n) * k), scales(size_t(n) * k / 32), bf16_prepared(size_t(n) * k) {
    std::mt19937 rng(seed);
    std::vector<float> s(size_t(n) * k / 32);
    std::vector<uint16_t> w(size_t(n) * k);
    for (float& z : s) z = std::ldexp(1.f, int(rng() % 14) - 17);
    for (size_t i = 0; i < w.size(); ++i) {
      const float val = (int(rng() % 2049) - 1024) * std::ldexp(1.f, -int(rng() % 10));
      w[i] = format::Bfloat(val * s[i / 32]);
    }
    // Exercise subnormal scale exponents e in 1..9 too.
    for (int e = 1; e < 10 && size_t(e) < s.size(); ++e) {
      s[e] = std::ldexp(1.f, e - 127);
      for (int j = 0; j < 32; ++j) w[32 * e + j] = format::Bfloat(s[e] * j / 16.f);
    }
    Buffer<uint16_t> dw(w);
    Buffer<float> ds(s);
    Buffer<int> bad(std::vector<int>{0});
    NK_CHECK(PackMx8(dw.ptr, ds.ptr, codes.ptr, scales.ptr, n, k, bad.ptr, nullptr, striped));
    assert(bad.Get()[0] == 0);
    NK_CHECK(PrepareDense(dw.ptr, ds.ptr, w.size(), bad.ptr, nullptr));
    assert(bad.Get()[0] == 0);
    NK_CHECK(hipMemcpy(bf16_prepared.ptr, dw.ptr, w.size() * sizeof(uint16_t), hipMemcpyDeviceToDevice));
    view = {codes.ptr, scales.ptr, n, k, striped};
  }
};

std::vector<float> MakeInputs(int rows, int k, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<float> x(size_t(rows) * k);
  for (float& v : x) v = format::Expand(format::Bfloat((int(rng() % 4097) - 2048) * 0x1p-11f));
  return x;
}

void CheckMx8Projection(int n, int k, bool striped) {
  constexpr int kMaxRows = 513;
  PackedMx8 mx(n, k, striped, uint32_t(n * 31 + k + int(striped)));
  auto x_host = MakeInputs(kMaxRows, k, uint32_t(n + k * 7));
  Buffer<float> dx(x_host), dprep(size_t(kMaxRows) * k);
  NK_CHECK(PrepareInput(dx.ptr, dprep.ptr, size_t(kMaxRows) * k, true, nullptr));

  Buffer<float> ref(size_t(kMaxRows) * n);
  const dim3 ref_grid((n + 127) / 128, (kMaxRows + 127) / 128);
  linear::DensePanelKernel<mx8::Fragments, true><<<ref_grid, 256>>>(
      mx8::Fragments{mx.view}, dprep.ptr, ref.ptr, kMaxRows, n, k, n);
  NK_CHECK(hipGetLastError());
  const auto ref_host = ref.Get();

  // Cross-check row 0 against FP64 CPU reference from prepared BF16 weights.
  {
    const auto w_host = mx.bf16_prepared.Get();
    const auto p_host = dprep.Get();
    for (int col = 0; col < std::min(n, 64); ++col) {
      double acc = 0.0;
      for (int j = 0; j < k; ++j) acc += double(format::Expand(w_host[size_t(col) * k + j])) * double(p_host[j]);
      const float expected = format::Expand(format::Bfloat(float(acc)));
      const float got = ref_host[col];
      assert(std::abs(got - expected) <= std::max(1e-3f, std::abs(expected) * 2e-2f));
    }
  }

  Buffer<uint16_t> tile(size_t(n) * k);
  Buffer<float> out(size_t(kMaxRows + 128) * n);
  NK_CHECK(np::ExpandMx8(mx.view, tile.ptr));

  for (int rows : {1, 16, 32, 64, 128, 129, 256, 257, 512, 513}) {
    const int padded = g64::PanelRows(rows);
    Buffer<uint16_t> packed(size_t(padded) * k);
    if (k == 3072) NK_CHECK((g64::PackInput<3072, true>(dx.ptr, packed.ptr, rows)));
    else if (k == 4096) NK_CHECK((g64::PackInput<4096, true>(dx.ptr, packed.ptr, rows)));
    else NK_CHECK((g64::PackInput<12288, true>(dx.ptr, packed.ptr, rows)));
    Poison(out);
    NK_CHECK(np::ProjectMx8Tiles(mx.view, packed.ptr, out.ptr, rows, tile.ptr, true));
    CheckBitwiseWithCanary(out, ref_host, size_t(rows) * n, "Mx8TileProduct");

    if (brief::DenseFits(rows, k)) {
      Poison(out);
      NK_CHECK(np::ProjectMx8Short(mx.view, dprep.ptr, out.ptr, rows));
      CheckBitwiseWithCanary(out, ref_host, size_t(rows) * n, "Mx8Short");
    }
  }
  std::printf("PASS MXFP8 TileProduct+Short n=%d k=%d striped=%d (bitwise across rows=1..513)\n",
              n, k, int(striped));
}

void CheckMx8Attention() {
  constexpr int kMaxRows = 513, k = 3072;
  PackedMx8 q(4096, k, false, 101), kk(256, k, false, 102), v(256, k, false, 103);
  Buffer<float> dx(MakeInputs(kMaxRows, k, 104)), dprep(size_t(kMaxRows) * k);
  NK_CHECK(PrepareInput(dx.ptr, dprep.ptr, size_t(kMaxRows) * k, true, nullptr));

  Buffer<float> rq(size_t(kMaxRows) * 4096), rk(size_t(kMaxRows) * 256), rv(size_t(kMaxRows) * 256);
  auto run_ref = [&](Mx8Matrix m, float* dst) {
    linear::DensePanelKernel<mx8::Fragments, true><<<dim3((m.n + 127) / 128, (kMaxRows + 127) / 128), 256>>>(
        mx8::Fragments{m}, dprep.ptr, dst, kMaxRows, m.n, k, m.n);
    NK_CHECK(hipGetLastError());
  };
  run_ref(q.view, rq.ptr);
  run_ref(kk.view, rk.ptr);
  run_ref(v.view, rv.ptr);
  const auto hq = rq.Get(), hk = rk.Get(), hv = rv.Get();

  Buffer<uint16_t> tile(size_t(4608) * k);
  Buffer<float> yq(size_t(kMaxRows + 128) * 4096), yk(size_t(kMaxRows + 128) * 256), yv(size_t(kMaxRows + 128) * 256);
  for (int rows : {128, 129, 256, 257, 512, 513}) {
    Buffer<uint16_t> packed(size_t(g64::PanelRows(rows)) * k);
    Poison(yq);
    Poison(yk);
    Poison(yv);
    NK_CHECK(np::ProjectMx8Attention(q.view, kk.view, v.view, dx.ptr, yq.ptr, yk.ptr, yv.ptr,
                                     rows, packed.ptr, tile.ptr));
    CheckBitwiseWithCanary(yq, hq, size_t(rows) * 4096, "Mx8Attention.Q");
    CheckBitwiseWithCanary(yk, hk, size_t(rows) * 256, "Mx8Attention.K");
    CheckBitwiseWithCanary(yv, hv, size_t(rows) * 256, "Mx8Attention.V");
  }
  std::printf("PASS MXFP8 fused Attention Q+K+V (4608x3072) bitwise across rows=128..513\n");
}

void CheckMx8DensePair(int inner, bool striped_w2) {
  constexpr int kMaxRows = 513, k = 3072;
  PackedMx8 w1(inner, k, false, uint32_t(200 + inner));
  PackedMx8 w2(k, inner, striped_w2, uint32_t(300 + inner));
  Buffer<float> dx(MakeInputs(kMaxRows, k, 205)), dprep1(size_t(kMaxRows) * k);
  Buffer<float> dmid(size_t(kMaxRows) * inner), dprep2(size_t(kMaxRows) * inner), ref(size_t(kMaxRows) * k);
  NK_CHECK(PrepareInput(dx.ptr, dprep1.ptr, size_t(kMaxRows) * k, true, nullptr));
  linear::DensePanelKernel<mx8::Fragments, true><<<dim3(inner / 128, (kMaxRows + 127) / 128), 256>>>(
      mx8::Fragments{w1.view}, dprep1.ptr, dmid.ptr, kMaxRows, inner, k, inner);
  NK_CHECK(hipGetLastError());
  linear::InputKernel<true><<<(size_t(kMaxRows) * inner) / 256, 256>>>(dmid.ptr, dprep2.ptr, size_t(kMaxRows) * inner, true);
  NK_CHECK(hipGetLastError());
  linear::DensePanelKernel<mx8::Fragments, true><<<dim3(k / 128, (kMaxRows + 127) / 128), 256>>>(
      mx8::Fragments{w2.view}, dprep2.ptr, ref.ptr, kMaxRows, k, inner, k);
  NK_CHECK(hipGetLastError());
  const auto ref_host = ref.Get();

  Buffer<uint16_t> act(linear::kActivationCount), dense_act(linear::kActivationCount);
  NK_CHECK(linear::InitActivationTable(act.ptr, dense_act.ptr));
  Buffer<uint16_t> tile(size_t(inner) * k);
  Buffer<float> out(size_t(kMaxRows + 128) * k);

  for (int rows : {128, 129, 256, 257, 512, 513}) {
    const int padded = g64::PanelRows(rows);
    Buffer<uint16_t> packed(size_t(padded) * k), mid(size_t(padded) * inner);
    Poison(out);
    NK_CHECK(np::ProjectMx8DensePair(w1.view, w2.view, dx.ptr, out.ptr, rows, packed.ptr, mid.ptr,
                                     tile.ptr, tile.ptr, dense_act.ptr));
    CheckBitwiseWithCanary(out, ref_host, size_t(rows) * k, "Mx8DensePair");
  }
  std::printf("PASS MXFP8 fused DensePair inner=%d striped_w2=%d bitwise across rows=128..513\n",
              inner, int(striped_w2));
}

template <unsigned K, bool Round>
void CheckHuffmanProjection(int n) {
  constexpr int kMaxRows = 513;
  // Include a forced raw (incompressible) group so mixed raw+compressed workgroups are tested.
  const auto weights = huffman_fixture::Weights(n, int(K), true);
  crucible::nemochonk::LosslessMatrix hm;
  hm.Load(weights);
  Buffer<uint16_t> dw(weights), tile(size_t(n) * K);
  Buffer<float> dx(MakeInputs(kMaxRows, int(K), uint32_t(n * 17 + K))), ref(size_t(kMaxRows) * n);
  linear::DensePanelKernel<linear::DenseBf, Round><<<dim3((n + 127) / 128, (kMaxRows + 127) / 128), 256>>>(
      linear::DenseBf{dw.ptr}, dx.ptr, ref.ptr, kMaxRows, n, int(K), n);
  NK_CHECK(hipGetLastError());
  const auto ref_host = ref.Get();

  NK_CHECK(np::ExpandHuffman<K>(hm.view, tile.ptr));
  Buffer<float> out(size_t(kMaxRows + 128) * n);
  for (int rows : {16, 32, 64, 128, 129, 256, 257, 512, 513}) {
    Buffer<uint16_t> packed(size_t(g64::PanelRows(rows)) * K);
    NK_CHECK(g64::PackInput<int(K)>(dx.ptr, packed.ptr, rows));
    Poison(out);
    NK_CHECK((np::ProjectHuffmanTiles<K, Round>(hm.view, packed.ptr, out.ptr, rows, n, tile.ptr, true)));
    CheckBitwiseWithCanary(out, ref_host, size_t(rows) * n, "HuffmanTileProduct");
  }
  std::printf("PASS Huffman TileProduct n=%d k=%u round=%d (raw+compressed, bitwise rows=16..513)\n",
              n, K, int(Round));
}

void CheckHuffmanSpecialBits() {
  // Verify ExpandHuffman<3072> preserves all 65,536 BF16 encodings including -0, subnormals, Inf, NaN payloads.
  constexpr int n = 128, k = 3072;
  std::vector<uint16_t> weights(size_t(n) * k, 0x3f80);
  for (size_t i = 0; i < 65536; ++i) weights[i] = uint16_t(i);
  const uint16_t special[] = {0x8000, 0x0001, 0x8001, 0x7f80, 0xff80, 0x7fc1, 0xff81};
  std::copy_n(special, std::size(special), weights.end() - k);
  crucible::nemochonk::LosslessMatrix hm;
  hm.Load(weights);
  Buffer<uint16_t> tile(weights.size());
  NK_CHECK(np::ExpandHuffman<3072>(hm.view, tile.ptr));
  const auto got = tile.Get();
  for (int row = 0; row < n; ++row) {
    for (int col = 0; col < k; ++col) {
      const int p = col / 8, lane = col % 8;
      const size_t tiled_idx = (size_t(p) * 128 + size_t(row)) * 8 + size_t(lane);
      assert(got[tiled_idx] == weights[size_t(row) * k + col]);
    }
  }
  std::printf("PASS Huffman ExpandHuffman<3072> preserves all 65,536 BF16 bit patterns\n");
}

void CheckHuffmanGdpAndLogits() {
  constexpr int kMaxRows = 513, k = 3072;
  const auto wq = huffman_fixture::Weights(3072, k, true);
  const auto wk = huffman_fixture::Weights(9216, k, true);
  const auto wv = huffman_fixture::Weights(4608, k, true);
  const auto wg = huffman_fixture::Weights(1536, k, true);
  const auto wd = huffman_fixture::Weights(24, k, false);
  const auto wb = huffman_fixture::Weights(72, k, false);
  crucible::nemochonk::LosslessMatrix hq, hk, hv, hg, hd, hb;
  hq.Load(wq);
  hk.Load(wk);
  hv.Load(wv);
  hg.Load(wg);
  hd.Load(wd);
  hb.Load(wb);

  Buffer<float> dx(MakeInputs(kMaxRows, k, 909));
  std::vector<uint16_t> w_gdp;
  w_gdp.reserve(size_t(18432) * k);
  w_gdp.insert(w_gdp.end(), wq.begin(), wq.end());
  w_gdp.insert(w_gdp.end(), wk.begin(), wk.end());
  w_gdp.insert(w_gdp.end(), wv.begin(), wv.end());
  w_gdp.insert(w_gdp.end(), wg.begin(), wg.end());
  Buffer<uint16_t> dw_gdp(w_gdp);
  Buffer<float> ref_gdp(size_t(kMaxRows) * 18432);
  linear::DensePanelKernel<linear::DenseBf, true><<<dim3(18432 / 128, (kMaxRows + 127) / 128), 256>>>(
      linear::DenseBf{dw_gdp.ptr}, dx.ptr, ref_gdp.ptr, kMaxRows, 18432, k, 18432);
  NK_CHECK(hipGetLastError());
  const auto ref_gdp_fp32 = ref_gdp.Get();
  std::vector<uint16_t> ref_gdp_bf16(ref_gdp_fp32.size());
  for (size_t i = 0; i < ref_gdp_fp32.size(); ++i) ref_gdp_bf16[i] = format::Bfloat(ref_gdp_fp32[i]);

  std::vector<uint16_t> w_log;
  w_log.reserve(size_t(96) * k);
  w_log.insert(w_log.end(), wd.begin(), wd.end());
  w_log.insert(w_log.end(), wb.begin(), wb.end());
  Buffer<uint16_t> dw_log(w_log);
  Buffer<float> ref_log(size_t(kMaxRows) * 96);
  linear::DensePanelKernel<linear::DenseBf, true><<<dim3(1, (kMaxRows + 127) / 128), 256>>>(
      linear::DenseBf{dw_log.ptr}, dx.ptr, ref_log.ptr, kMaxRows, 96, k, 96);
  NK_CHECK(hipGetLastError());
  const auto ref_log_host = ref_log.Get();

  Buffer<uint16_t> tile(size_t(18432) * k);
  Buffer<float> out_fp32(size_t(kMaxRows + 128) * 18432), out_log(size_t(kMaxRows + 128) * 96);
  Buffer<uint16_t> out_bf16(size_t(kMaxRows + 128) * 18432);

  for (int rows : {16, 64, 128, 129, 256, 257, 512, 513}) {
    Buffer<uint16_t> packed(size_t(g64::PanelRows(rows)) * k);
    NK_CHECK(g64::PackInput<k>(dx.ptr, packed.ptr, rows));
    Poison(out_fp32);
    NK_CHECK(np::ProjectHuffmanGdpTiles(hq.view, hk.view, hv.view, hg.view, packed.ptr, out_fp32.ptr,
                                        rows, tile.ptr, false));
    CheckBitwiseWithCanary(out_fp32, ref_gdp_fp32, size_t(rows) * 18432, "HuffmanGdp.FP32");

    Poison(out_bf16);
    NK_CHECK(np::ProjectHuffmanGdpTiles(hq.view, hk.view, hv.view, hg.view, packed.ptr, out_bf16.ptr,
                                        rows, tile.ptr, true));
    CheckBitwiseWithCanary(out_bf16, ref_gdp_bf16, size_t(rows) * 18432, "HuffmanGdp.CompactBF16");

    Poison(out_log);
    NK_CHECK(np::ProjectHuffmanLogits(hd.view, hb.view, packed.ptr, out_log.ptr, rows, tile.ptr));
    CheckBitwiseWithCanary(out_log, ref_log_host, size_t(rows) * 96, "HuffmanLogits");
  }
  std::printf("PASS Huffman GDP (18432x3072 compact+fp32) & LogitPanelBf16 (96x3072) bitwise rows=16..513\n");
}

void CheckHuffmanNarrow() {
  constexpr int kMaxRows = 513, n = 4, k = 3072;
  const auto w = huffman_fixture::Weights(n, k, false);
  crucible::nemochonk::LosslessMatrix hm;
  hm.Load(w);
  Buffer<uint16_t> dw(w), tile(size_t(n) * k);
  Buffer<float> dx(MakeInputs(kMaxRows, k, 707)), ref(size_t(kMaxRows) * n), out(size_t(kMaxRows + 128) * n);
  linear::DensePanelKernel<linear::DenseBf, true><<<dim3(1, (kMaxRows + 127) / 128), 256>>>(
      linear::DenseBf{dw.ptr}, dx.ptr, ref.ptr, kMaxRows, n, k, n);
  NK_CHECK(hipGetLastError());
  const auto ref_host = ref.Get();
  for (int rows : {16, 129, 513}) {
    Poison(out);
    NK_CHECK(np::ProjectHuffmanNarrow(hm.view, dx.ptr, out.ptr, rows, n, tile.ptr));
    CheckBitwiseWithCanary(out, ref_host, size_t(rows) * n, "HuffmanNarrow");
  }
  std::printf("PASS Huffman Narrow (4x3072) bitwise rows=16..513\n");
}

void CheckNativeMixtureDownQ8() {
  // Verify the native_prefill=mx8 Mixture path for Q8_G64 panel routed_expert_down_proj (768x3072):
  // ProjectTiles must reject bits=8, and ProjectGate<false> must match g64::Project<false> bitwise.
  constexpr int kMaxRows = 513, n = 768, k = 3072;
  std::mt19937 rng(76803072u);
  std::vector<uint16_t> w_host(size_t(n) * k);
  for (uint16_t& v : w_host) v = format::Bfloat((int(rng() % 2049) - 1024) * 0x1p-11f);
  Buffer<uint16_t> dw(w_host), dscales(size_t(n) * k / 64), tile(size_t(n) * k);
  Buffer<uint8_t> dvals(size_t(n) * k);
  Buffer<int> bad(std::vector<int>{0});
  g64::Matrix down{dvals.ptr, dscales.ptr, n, k, /*panel=*/true, /*bits=*/8};
  NK_CHECK(g64::Pack<false>(dw.ptr, down, bad.ptr));
  assert(bad.Get()[0] == 0);

  Buffer<float> dx(MakeInputs(kMaxRows, k, 76803073u)), ref(size_t(kMaxRows) * n);
  NK_CHECK(g64::Project<false>(down, dx.ptr, ref.ptr, kMaxRows, /*prefill=*/true));
  const auto ref_host = ref.Get();

  Buffer<float> out(size_t(kMaxRows + 128) * n);
  {
    Buffer<uint16_t> packed(size_t(g64::PanelRows(128)) * k);
    NK_CHECK(g64::PackInput<k>(dx.ptr, packed.ptr, 128));
    assert(g64::ProjectTiles<false>(down, packed.ptr, out.ptr, 128, tile.ptr) == hipErrorInvalidValue);
  }
  for (int rows : {128, 129, 256, 257, 512, 513}) {
    Buffer<uint16_t> packed(size_t(g64::PanelRows(rows)) * k);
    NK_CHECK(g64::PackInput<k>(dx.ptr, packed.ptr, rows));
    Poison(out);
    NK_CHECK(g64::ProjectGate<false>(down, packed.ptr, out.ptr, rows));
    CheckBitwiseWithCanary(out, ref_host, size_t(rows) * n, "NativeMixtureDownQ8");
  }
  std::printf("PASS Q8_G64 panel Mixture down_proj (768x3072) ProjectGate bitwise rows=128..513\n");
}

}  // namespace

int main() {
  CheckHuffmanSpecialBits();
  CheckNativeMixtureDownQ8();
  // All NemoChonk MXFP8 shapes (unstriped & striped K=4096).
  for (auto [n, k, striped] : {std::tuple{256, 3072, false}, std::tuple{512, 3072, false},
                               std::tuple{4096, 3072, false}, std::tuple{12288, 3072, false},
                               std::tuple{3072, 4096, true}, std::tuple{3072, 12288, false}}) {
    CheckMx8Projection(n, k, striped);
  }
  CheckMx8Attention();
  CheckMx8DensePair(4096, true);
  CheckMx8DensePair(12288, false);

  // All NemoChonk BF16 Huffman TileProduct shapes.
  CheckHuffmanProjection<3072, true>(128);
  CheckHuffmanProjection<3072, false>(512);
  CheckHuffmanProjection<3072, false>(768);
  CheckHuffmanProjection<3072, true>(1536);
  CheckHuffmanProjection<3072, true>(3072);
  CheckHuffmanProjection<1536, true>(3072);
  CheckHuffmanProjection<768, true>(3072);
  CheckHuffmanGdpAndLogits();
  CheckHuffmanNarrow();

  NK_CHECK(hipDeviceSynchronize());
  std::printf("ALL NATIVE TILEPRODUCT PREFILL GPU PARITY CHECKS PASSED\n");
  return 0;
}
