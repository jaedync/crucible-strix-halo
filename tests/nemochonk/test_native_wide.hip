// SPDX-License-Identifier: Apache-2.0
// Standalone gfx1151 GPU parity test & microbenchmark for native wide BF16/panel fusion kernels.
#include "huffman_fixture.h"
#include "kernel_fixture.h"
#include "kernel_gdp_ref.h"
#include "../../engine/model/nemochonk/ops.h"
#include "../../engine/model/nemochonk/kernels/native_wide.h"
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
namespace nw = crucible::nemochonk::kernels::native_wide;
namespace r = gdp_reference;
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
  Mx8Matrix view{};

  PackedMx8(int n, int k, bool striped, uint32_t seed)
      : codes(size_t(n) * k), scales(size_t(n) * k / 32) {
    std::mt19937 rng(seed);
    std::vector<float> s(size_t(n) * k / 32);
    std::vector<uint16_t> w(size_t(n) * k);
    for (float& z : s) z = std::ldexp(1.f, int(rng() % 14) - 17);
    for (size_t i = 0; i < w.size(); ++i) {
      const float val = (int(rng() % 2049) - 1024) * std::ldexp(1.f, -int(rng() % 10));
      w[i] = format::Bfloat(val * s[i / 32]);
    }
    Buffer<uint16_t> dw(w);
    Buffer<float> ds(s);
    Buffer<int> bad(std::vector<int>{0});
    NK_CHECK(PackMx8(dw.ptr, ds.ptr, codes.ptr, scales.ptr, n, k, bad.ptr, nullptr, striped));
    assert(bad.Get()[0] == 0);
    view = {codes.ptr, scales.ptr, n, k, striped};
  }
};

std::vector<float> MakeInputs(int rows, int k, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<float> x(size_t(rows) * k);
  for (float& v : x) v = format::Expand(format::Bfloat((int(rng() % 4097) - 2048) * 0x1p-11f));
  return x;
}

template <class F>
double TimeKernelMs(F&& fn, int warmup = 4, int iters = 16) {
  for (int i = 0; i < warmup; ++i) fn();
  NK_CHECK(hipDeviceSynchronize());
  hipEvent_t s, e;
  NK_CHECK(hipEventCreate(&s));
  NK_CHECK(hipEventCreate(&e));
  std::vector<double> samples;
  samples.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    NK_CHECK(hipEventRecord(s, nullptr));
    fn();
    NK_CHECK(hipEventRecord(e, nullptr));
    NK_CHECK(hipEventSynchronize(e));
    float ms = 0.f;
    NK_CHECK(hipEventElapsedTime(&ms, s, e));
    samples.push_back(double(ms));
  }
  NK_CHECK(hipEventDestroy(s));
  NK_CHECK(hipEventDestroy(e));
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

template <unsigned K>
void CheckHuffmanBf16Producer() {
  constexpr int kMaxRows = 513, n = 3072;
  const auto weights = huffman_fixture::Weights(n, int(K), true);
  crucible::nemochonk::LosslessMatrix hm;
  hm.Load(weights);
  Buffer<uint16_t> tile(size_t(n) * K);
  NK_CHECK(np::ExpandHuffman<K>(hm.view, tile.ptr));

  Buffer<float> dx(MakeInputs(kMaxRows, int(K), 1000 + K));
  Buffer<float> ref_fp32(size_t(kMaxRows) * n);
  Buffer<uint16_t> out_bf16(size_t(kMaxRows + 16) * n);

  for (int rows : {1, 16, 31, 127, 128, 129, 257, 513}) {
    Buffer<uint16_t> packed(size_t(g64::PanelRows(rows)) * K);
    NK_CHECK(g64::PackInput<int(K)>(dx.ptr, packed.ptr, rows));
    NK_CHECK((np::ProjectHuffmanTiles<K, true>(hm.view, packed.ptr, ref_fp32.ptr, rows, n, tile.ptr, true)));
    const auto ref_f = ref_fp32.Get();
    std::vector<uint16_t> ref_b(size_t(rows) * n);
    for (size_t i = 0; i < ref_b.size(); ++i) ref_b[i] = format::Bfloat(ref_f[i]);
    Poison(out_bf16);
    NK_CHECK((nw::ProjectHuffmanTilesBf16<K>(hm.view, packed.ptr, out_bf16.ptr, rows, n, tile.ptr, true)));
    CheckBitwiseWithCanary(out_bf16, ref_b, size_t(rows) * n, "ProjectHuffmanTilesBf16");
  }
  std::printf("PASS ProjectHuffmanTilesBf16<K=%u> bitwise across rows=1..513\n", K);
}

void CheckMx8Bf16AndPreparedProducers() {
  constexpr int kMaxRows = 513, n = 3072, k_dsa = 4096;
  PackedMx8 wo(n, k_dsa, true, 401);
  Buffer<uint16_t> tile(size_t(n) * k_dsa);
  NK_CHECK(np::ExpandMx8(wo.view, tile.ptr));
  Buffer<float> dx(MakeInputs(kMaxRows, k_dsa, 402));
  Buffer<float> ref_fp32(size_t(kMaxRows) * n);
  Buffer<uint16_t> out_bf16(size_t(kMaxRows + 16) * n);

  for (int rows : {1, 16, 31, 127, 128, 129, 257, 513}) {
    Buffer<uint16_t> packed(size_t(g64::PanelRows(rows)) * k_dsa);
    NK_CHECK((g64::PackInput<k_dsa, true>(dx.ptr, packed.ptr, rows)));
    NK_CHECK(np::ProjectMx8Tiles(wo.view, packed.ptr, ref_fp32.ptr, rows, tile.ptr, true));
    const auto ref_f = ref_fp32.Get();
    std::vector<uint16_t> ref_b(size_t(rows) * n);
    for (size_t i = 0; i < ref_b.size(); ++i) ref_b[i] = format::Bfloat(ref_f[i]);
    Poison(out_bf16);
    NK_CHECK(nw::ProjectMx8TilesBf16(wo.view, packed.ptr, out_bf16.ptr, rows, tile.ptr, true));
    CheckBitwiseWithCanary(out_bf16, ref_b, size_t(rows) * n, "ProjectMx8TilesBf16");
  }
  std::printf("PASS ProjectMx8TilesBf16 (DSA wo) bitwise across rows=1..513\n");

  Buffer<uint16_t> act(linear::kActivationCount), dense_act(linear::kActivationCount);
  NK_CHECK(linear::InitActivationTable(act.ptr, dense_act.ptr));
  for (auto [inner, striped_w2] : {std::pair{4096, true}, std::pair{12288, false}}) {
    PackedMx8 w1(inner, 3072, false, uint32_t(500 + inner));
    PackedMx8 w2(3072, inner, striped_w2, uint32_t(600 + inner));
    Buffer<float> dx_d(MakeInputs(kMaxRows, 3072, uint32_t(700 + inner)));
    Buffer<uint16_t> tile_d(size_t(inner) * 3072);
    for (int rows : {1, 16, 31, 127, 128, 129, 257, 513}) {
      const int padded = g64::PanelRows(rows);
      Buffer<uint16_t> packed(size_t(padded) * 3072), mid(size_t(padded) * inner);
      NK_CHECK(np::ProjectMx8DensePair(w1.view, w2.view, dx_d.ptr, ref_fp32.ptr, rows,
                                       packed.ptr, mid.ptr, tile_d.ptr, tile_d.ptr, dense_act.ptr));
      const auto ref_f = ref_fp32.Get();
      std::vector<uint16_t> ref_b(size_t(rows) * 3072);
      for (size_t i = 0; i < ref_b.size(); ++i) ref_b[i] = format::Bfloat(ref_f[i]);
      Poison(out_bf16);
      NK_CHECK(nw::ProjectMx8DensePairBf16(w1.view, w2.view, dx_d.ptr, out_bf16.ptr, rows,
                                           packed.ptr, mid.ptr, tile_d.ptr, tile_d.ptr, dense_act.ptr));
      CheckBitwiseWithCanary(out_bf16, ref_b, size_t(rows) * 3072, "ProjectMx8DensePairBf16");

      if (rows % 128 == 0) {
        NK_CHECK((g64::PackInput<3072, true>(dx_d.ptr, packed.ptr, rows)));
        Poison(out_bf16);
        NK_CHECK(nw::ProjectMx8DensePairPrepared(w1.view, w2.view, packed.ptr, out_bf16.ptr, true, rows,
                                                 mid.ptr, tile_d.ptr, tile_d.ptr, dense_act.ptr));
        CheckBitwiseWithCanary(out_bf16, ref_b, size_t(rows) * 3072, "ProjectMx8DensePairPrepared");
      }
    }
    std::printf("PASS ProjectMx8DensePairBf16+Prepared inner=%d striped_w2=%d bitwise rows=1..513\n",
                inner, int(striped_w2));
  }

  // NarrowPanelBf16 (4 x 3072 DSA weights_proj from raw panel, aligned and unaligned rows).
  {
    const auto w = huffman_fixture::Weights(4, 3072, false);
    crucible::nemochonk::LosslessMatrix hm;
    hm.Load(w);
    Buffer<uint16_t> tile_n(size_t(4) * 3072);
    Buffer<float> dx_n(MakeInputs(540, 3072, 811)), ref_n(size_t(540) * 4), out_n(size_t(540 + 16) * 4);
    for (int rows : {65, 127, 128, 129, 256, 257, 512, 540}) {
      Buffer<uint16_t> packed(size_t(g64::PanelRows(rows)) * 3072);
      NK_CHECK(g64::PackInput<3072>(dx_n.ptr, packed.ptr, rows));
      NK_CHECK(np::ProjectHuffmanNarrow(hm.view, dx_n.ptr, ref_n.ptr, rows, 4, tile_n.ptr));
      Poison(out_n);
      NK_CHECK(nw::ProjectHuffmanNarrowPanel(hm.view, packed.ptr, out_n.ptr, rows, 4, tile_n.ptr));
      CheckBitwiseWithCanary(out_n, ref_n.Get(), size_t(rows) * 4, "ProjectHuffmanNarrowPanel");
    }
    std::printf("PASS ProjectHuffmanNarrowPanel (4x3072) bitwise rows=65..540\n");

    // Q8_G64 NarrowPanelBf16 (4 x 3072 DSA weights_proj from raw panel, aligned and unaligned rows).
    std::vector<uint8_t> q8_vals(size_t(4) * 3072);
    std::vector<uint16_t> q8_scales(size_t(4) * (3072 / 64));
    for (size_t i = 0; i < q8_vals.size(); ++i) q8_vals[i] = uint8_t(int8_t(int((i * 19 + 7) % 251) - 125));
    for (size_t i = 0; i < q8_scales.size(); ++i) q8_scales[i] = format::Bfloat(0.01f + 0.002f * float(i % 17));
    Buffer<uint8_t> d_q8v(q8_vals);
    Buffer<uint16_t> d_q8s(q8_scales);
    const g64::Matrix q8_mat{d_q8v.ptr, d_q8s.ptr, 4, 3072, false, 8};
    for (int rows : {65, 127, 128, 129, 256, 257, 512, 540}) {
      Buffer<uint16_t> packed(size_t(g64::PanelRows(rows)) * 3072);
      NK_CHECK(g64::PackInput<3072>(dx_n.ptr, packed.ptr, rows));
      NK_CHECK(np::ProjectQ8Narrow(q8_mat, dx_n.ptr, ref_n.ptr, rows, tile_n.ptr));
      Poison(out_n);
      NK_CHECK(nw::ProjectQ8NarrowPanel(q8_mat, packed.ptr, out_n.ptr, rows, tile_n.ptr));
      CheckBitwiseWithCanary(out_n, ref_n.Get(), size_t(rows) * 4, "ProjectQ8NarrowPanel");
    }
    std::printf("PASS ProjectQ8NarrowPanel (4x3072) bitwise rows=65..540\n");
  }
}

void CheckAllWideFusions() {
  r::Random rng;
  constexpr int kCanaryRows = 4;
  constexpr int kWidth = kWideWidth;

  auto prepare_fixture = [&](int rows, r::WideFixture& x, std::vector<uint16_t>& s_bf16,
                             std::vector<uint16_t>& u_bf16, std::vector<uint16_t>& e_bf16) {
    rng.init(x);
    if (rows >= 1) {
      x.update[0] = -0.0f;
      x.update[1] = std::bit_cast<float>(0x00010000u);
      x.update[2] = 0.0f;
      x.update[3] = -128.5f;
      x.extra[0] = 0.0f;
      x.extra[1] = std::bit_cast<float>(0x80010000u);
    }
    s_bf16.resize(x.streams.size());
    u_bf16.resize(x.update.size());
    e_bf16.resize(x.extra.size());
    for (size_t i = 0; i < s_bf16.size(); ++i) {
      s_bf16[i] = format::Bfloat(x.streams[i]);
      x.streams[i] = format::Expand(s_bf16[i]);
    }
    for (size_t i = 0; i < u_bf16.size(); ++i) {
      u_bf16[i] = format::Bfloat(x.update[i]);
      x.update[i] = format::Expand(u_bf16[i]);
      e_bf16[i] = format::Bfloat(x.extra[i]);
      x.extra[i] = format::Expand(e_bf16[i]);
    }
  };

  // 1. Design A: ApplyWideBf16 (row-major & panel GroupRows=2,4) across rows 1..8192.
  auto check_design_a = [&](int rows, bool two, bool extra, bool panel) {
    r::WideFixture x(rows);
    std::vector<uint16_t> s_bf16, u_bf16, e_bf16;
    prepare_fixture(rows, x, s_bf16, u_bf16, e_bf16);

    Buffer<float> d_read(x.read), d_read2(x.read2), d_write(x.write), d_ret(x.retention);
    Buffer<uint16_t> d_norm(x.norm), d_norm2(x.norm2);
    Buffer<float> d_u_fp32(x.update), d_e_fp32(x.extra);
    Buffer<uint16_t> d_u_bf16(u_bf16), d_e_bf16(e_bf16);
    Buffer<WideFactors> d_factors(1);
    PrepareWide<<<1, 32>>>(d_read.ptr, two ? d_read2.ptr : nullptr, d_write.ptr, d_ret.ptr, d_factors.ptr);
    NK_CHECK(hipGetLastError());
    const WideFactors factors = d_factors.Get()[0];

    const size_t s_elems = size_t(rows) * 3 * kWidth;
    const size_t o_elems = size_t(rows) * kWidth;
    const size_t p_elems = size_t(g64::PanelRows(rows)) * kWidth;
    Buffer<uint16_t> ref_streams(s_bf16);
    Buffer<float> ref_a(o_elems), ref_b(o_elems);
    Buffer<uint16_t> ref_ap(p_elems), ref_bp(p_elems);
    WideRead ra_ref{d_read.ptr, d_norm.ptr, ref_a.ptr};
    WideRead rb_ref = two ? WideRead{d_read2.ptr, d_norm2.ptr, ref_b.ptr} : WideRead{};
    WideWrite ww_ref{d_u_fp32.ptr, extra ? d_e_fp32.ptr : nullptr, d_write.ptr, d_ret.ptr};
    NK_CHECK(ApplyWide<false>(nullptr, rows, ref_streams.ptr, ra_ref, rb_ref, ww_ref, factors));
    if (panel) {
      NK_CHECK((g64::PackInput<kWidth, false>(ref_a.ptr, ref_ap.ptr, rows)));
      if (two) NK_CHECK((g64::PackInput<kWidth, false>(ref_b.ptr, ref_bp.ptr, rows)));
    }
    NK_CHECK(hipDeviceSynchronize());
    const auto ref_s_host = ref_streams.Get();
    const auto ref_ap_host = panel ? ref_ap.Get() : std::vector<uint16_t>{};
    const auto ref_bp_host = (panel && two) ? ref_bp.Get() : std::vector<uint16_t>{};

    Buffer<uint16_t> cand_streams(s_elems + size_t(kCanaryRows) * 3 * kWidth);
    Buffer<float> cand_a_f(o_elems + size_t(kCanaryRows) * kWidth), cand_b_f(o_elems + size_t(kCanaryRows) * kWidth);
    Buffer<uint16_t> cand_a_b(p_elems + size_t(kCanaryRows) * kWidth), cand_b_b(p_elems + size_t(kCanaryRows) * kWidth);

    auto run_a = [&](auto fn, const char* tag) {
      Poison(cand_streams);
      NK_CHECK(hipMemcpy(cand_streams.ptr, s_bf16.data(), s_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
      Poison(cand_a_f);
      Poison(cand_b_f);
      Poison(cand_a_b);
      Poison(cand_b_b);
      WideRead ra_c{d_read.ptr, d_norm.ptr, panel ? reinterpret_cast<float*>(cand_a_b.ptr) : cand_a_f.ptr};
      WideRead rb_c = two ? WideRead{d_read2.ptr, d_norm2.ptr,
                                     panel ? reinterpret_cast<float*>(cand_b_b.ptr) : cand_b_f.ptr}
                          : WideRead{};
      NK_CHECK(fn(cand_streams.ptr, ra_c, rb_c));
      NK_CHECK(hipDeviceSynchronize());
      CheckBitwiseWithCanary(cand_streams, ref_s_host, s_elems, tag);
      if (panel) {
        CheckBitwiseWithCanary(cand_a_b, ref_ap_host, p_elems, tag);
        if (two) CheckBitwiseWithCanary(cand_b_b, ref_bp_host, p_elems, tag);
      } else {
        CheckBitwiseWithCanary(cand_a_f, ref_a.Get(), o_elems, tag);
        if (two) CheckBitwiseWithCanary(cand_b_f, ref_b.Get(), o_elems, tag);
      }
    };

    if (panel) {
      run_a([&](uint16_t* s, WideRead ra, WideRead rb) {
        return nw::ApplyWideBf16<true, 2>(nullptr, rows, s, ra, rb, d_u_bf16.ptr, extra ? d_e_bf16.ptr : nullptr, factors);
      }, "DesignA.PanelG2");
      run_a([&](uint16_t* s, WideRead ra, WideRead rb) {
        return nw::ApplyWideBf16<true, 4>(nullptr, rows, s, ra, rb, d_u_bf16.ptr, extra ? d_e_bf16.ptr : nullptr, factors);
      }, "DesignA.PanelG4");
    } else {
      run_a([&](uint16_t* s, WideRead ra, WideRead rb) {
        return nw::ApplyWideBf16<false>(nullptr, rows, s, ra, rb, d_u_bf16.ptr, extra ? d_e_bf16.ptr : nullptr, factors);
      }, "DesignA.Row");
    }
  };

  for (int rows : {1, 16, 31, 65, 127, 128, 129, 257, 540}) {
    for (bool two : {false, true}) {
      for (bool extra : {false, true}) {
        check_design_a(rows, two, extra, false);
        check_design_a(rows, two, extra, true);
      }
    }
  }
  check_design_a(8192, true, true, false);
  check_design_a(8192, true, true, true);
  std::printf("PASS Design A: ApplyWideBf16 (row & panel G2/G4, aligned+unaligned rows=1..8192)\n");

  // 2. Designs B & C (prepared panel from Wide, GroupRows=2,4,8) + D1 (shortcut panel) + D2 (4-panel DSA + LayerNorm).
  auto check_bcd = [&](int rows, bool extra, bool q_norm) {
    r::WideFixture x(rows);
    std::vector<uint16_t> s_bf16, u_bf16, e_bf16;
    prepare_fixture(rows, x, s_bf16, u_bf16, e_bf16);

    // Random q_norm weight and bias for D2 LayerNorm parity.
    std::mt19937 qrng(999 + rows + int(extra));
    std::vector<uint16_t> q_w(kWidth), q_b(kWidth);
    for (int i = 0; i < kWidth; ++i) {
      q_w[i] = format::Bfloat(0.5f + float(int(qrng() % 1000)) * 0.001f);
      q_b[i] = format::Bfloat((int(qrng() % 2001) - 1000) * 0.001f);
    }

    Buffer<float> d_read(x.read), d_read2(x.read2), d_write(x.write), d_ret(x.retention);
    Buffer<uint16_t> d_norm(x.norm), d_norm2(x.norm2), d_qw(q_w), d_qb(q_b);
    Buffer<float> d_u_fp32(x.update), d_e_fp32(x.extra);
    Buffer<uint16_t> d_u_bf16(u_bf16), d_e_bf16(e_bf16);
    Buffer<WideFactors> d_factors(1);
    PrepareWide<<<1, 32>>>(d_read.ptr, d_read2.ptr, d_write.ptr, d_ret.ptr, d_factors.ptr);
    NK_CHECK(hipGetLastError());
    const WideFactors factors = d_factors.Get()[0];

    const size_t s_elems = size_t(rows) * 3 * kWidth;
    const size_t o_elems = size_t(rows) * kWidth;
    const size_t p_elems = size_t(g64::PanelRows(rows)) * kWidth;

    // Reference: stock ApplyWide<false> -> PackInput<3072, true/false> + Ops::Norm + PackInput<3072, true>.
    Buffer<uint16_t> ref_streams(s_bf16);
    Buffer<float> ref_x(o_elems), ref_sc(o_elems), ref_qn(o_elems);
    Buffer<uint16_t> ref_x_prep(p_elems), ref_x_raw(p_elems), ref_sc_raw(p_elems), ref_qn_prep(p_elems);
    NK_CHECK(ApplyWide<false>(nullptr, rows, ref_streams.ptr, {d_read.ptr, d_norm.ptr, ref_x.ptr},
                              {d_read2.ptr, d_norm2.ptr, ref_sc.ptr},
                              {d_u_fp32.ptr, extra ? d_e_fp32.ptr : nullptr, d_write.ptr, d_ret.ptr}, factors));
    NK_CHECK((g64::PackInput<kWidth, true>(ref_x.ptr, ref_x_prep.ptr, rows)));
    NK_CHECK((g64::PackInput<kWidth, false>(ref_x.ptr, ref_x_raw.ptr, rows)));
    NK_CHECK((g64::PackInput<kWidth, false>(ref_sc.ptr, ref_sc_raw.ptr, rows)));
    crucible::nemochonk::GpuOps::Norm(ref_qn.ptr, ref_x.ptr, d_qw.ptr, d_qb.ptr, rows, kWidth, false);
    NK_CHECK((g64::PackInput<kWidth, true>(ref_qn.ptr, ref_qn_prep.ptr, rows)));
    NK_CHECK(hipDeviceSynchronize());

    const auto h_ref_s = ref_streams.Get();
    const auto h_ref_x = ref_x.Get();
    const auto h_ref_xp = ref_x_prep.Get();
    const auto h_ref_xr = ref_x_raw.Get();
    const auto h_ref_sc = ref_sc_raw.Get();
    const auto h_ref_qp = ref_qn_prep.Get();

    Buffer<uint16_t> cand_s(s_elems + size_t(kCanaryRows) * 3 * kWidth);
    Buffer<float> cand_xf(o_elems + size_t(kCanaryRows) * kWidth);
    Buffer<uint16_t> cand_xp(p_elems + size_t(kCanaryRows) * kWidth);
    Buffer<uint16_t> cand_xr(p_elems + size_t(kCanaryRows) * kWidth);
    Buffer<uint16_t> cand_sc(p_elems + size_t(kCanaryRows) * kWidth);
    Buffer<uint16_t> cand_qp(p_elems + size_t(kCanaryRows) * kWidth);

    auto reset_s = [&] {
      Poison(cand_s);
      NK_CHECK(hipMemcpy(cand_s.ptr, s_bf16.data(), s_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    };

    // Designs B & C: ApplyWideSinglePanel for G2B2, G4B2, G4B4, G8B2, G8B4.
    auto check_bc = [&]<int G, int B>(const char* tag) {
      reset_s();
      Poison(cand_xp);
      WideRead ra{d_read.ptr, d_norm.ptr, reinterpret_cast<float*>(cand_xp.ptr)};
      NK_CHECK((nw::ApplyWideSinglePanel<true, true, G, B>(
          nullptr, rows, cand_s.ptr, ra, d_u_bf16.ptr, extra ? d_e_bf16.ptr : nullptr, factors)));
      NK_CHECK(hipDeviceSynchronize());
      CheckBitwiseWithCanary(cand_s, h_ref_s, s_elems, tag);
      CheckBitwiseWithCanary(cand_xp, h_ref_xp, p_elems, tag);
    };
    check_bc.template operator()<2, 2>("DesignBC.G2B2");
    check_bc.template operator()<4, 2>("DesignBC.G4B2");
    check_bc.template operator()<4, 4>("DesignBC.G4B4");
    check_bc.template operator()<8, 2>("DesignBC.G8B2");
    check_bc.template operator()<8, 4>("DesignBC.G8B4");

    // Design D1: ApplyWideShortcutPanel for G2B2, G4B2, G8B2.
    auto check_d1 = [&]<int G, int B>(const char* tag) {
      reset_s();
      Poison(cand_xf);
      Poison(cand_sc);
      WideRead ra{d_read.ptr, d_norm.ptr, cand_xf.ptr};
      WideRead rb{d_read2.ptr, d_norm2.ptr, reinterpret_cast<float*>(cand_sc.ptr)};
      NK_CHECK((nw::ApplyWideShortcutPanel<true, G, B>(
          nullptr, rows, cand_s.ptr, ra, rb, d_u_bf16.ptr, extra ? d_e_bf16.ptr : nullptr, factors)));
      NK_CHECK(hipDeviceSynchronize());
      CheckBitwiseWithCanary(cand_s, h_ref_s, s_elems, tag);
      CheckBitwiseWithCanary(cand_xf, h_ref_x, o_elems, tag);
      CheckBitwiseWithCanary(cand_sc, h_ref_sc, p_elems, tag);
    };
    check_d1.template operator()<2, 2>("DesignD1.G2B2");
    check_d1.template operator()<4, 2>("DesignD1.G4B2");
    check_d1.template operator()<8, 2>("DesignD1.G8B2");

    // Design D2: ApplyWideDsaPanels for G2 and G4 (both q_norm=false and q_norm=true).
    auto check_d2 = [&]<int G>(const char* tag) {
      reset_s();
      Poison(cand_xp);
      Poison(cand_xr);
      Poison(cand_sc);
      Poison(cand_qp);
      nw::DsaPanelOutputs out{cand_xp.ptr, cand_xr.ptr, cand_sc.ptr,
                              q_norm ? cand_qp.ptr : nullptr,
                              q_norm ? d_qw.ptr : nullptr,
                              q_norm ? d_qb.ptr : nullptr};
      NK_CHECK((nw::ApplyWideDsaPanels<true, G>(
          nullptr, rows, cand_s.ptr, {d_read.ptr, d_norm.ptr, nullptr}, {d_read2.ptr, d_norm2.ptr, nullptr},
          d_u_bf16.ptr, extra ? d_e_bf16.ptr : nullptr, factors, out, q_norm)));
      NK_CHECK(hipDeviceSynchronize());
      CheckBitwiseWithCanary(cand_s, h_ref_s, s_elems, tag);
      CheckBitwiseWithCanary(cand_xp, h_ref_xp, p_elems, tag);
      CheckBitwiseWithCanary(cand_xr, h_ref_xr, p_elems, tag);
      CheckBitwiseWithCanary(cand_sc, h_ref_sc, p_elems, tag);
      if (q_norm) CheckBitwiseWithCanary(cand_qp, h_ref_qp, p_elems, tag);
    };
    check_d2.template operator()<2>("DesignD2.G2");
    check_d2.template operator()<4>("DesignD2.G4");

    // A pass that keeps its update back, then the two ways to apply it later.
    const auto as_panel = [](const Buffer<uint16_t>& b) { return reinterpret_cast<float*>(b.ptr); };
    const auto poison_all = [&] {
      reset_s();
      for (auto* b : {&cand_xp, &cand_xr, &cand_sc}) Poison(*b);
    };
    WideFactors next = factors;
    for (int s = 0; s < 3; ++s) std::swap(next.values[0][s], next.values[1][s]), next.values[2][s] *= 0.75f;
    const nw::HeldUpdate held{d_u_bf16.ptr, factors};
    poison_all();
    NK_CHECK(nw::ApplyWideHoldPanel(nullptr, rows, cand_s.ptr, {d_read.ptr, d_norm.ptr, as_panel(cand_xp)}, d_u_bf16.ptr,
                                    factors));
    NK_CHECK(hipDeviceSynchronize());
    CheckBitwiseWithCanary(cand_s, s_bf16, s_elems, "Hold: the streams stay");
    if (!extra) CheckBitwiseWithCanary(cand_xp, h_ref_xp, p_elems, "Hold: panel");
    NK_CHECK(nw::ApplyHeld(nullptr, rows, cand_s.ptr, held));
    NK_CHECK(hipDeviceSynchronize());
    if (!extra) CheckBitwiseWithCanary(cand_s, h_ref_s, s_elems, "ApplyHeld");
    for (const bool pair : {false, true}) {
      Buffer<uint16_t> want_s(s_bf16), want_x(p_elems), want_sc(p_elems);
      const auto shortcut = [&](const Buffer<uint16_t>& b) {
        return pair ? WideRead{d_read2.ptr, d_norm2.ptr, as_panel(b)} : WideRead{};
      };
      const uint16_t* more = extra ? d_u_bf16.ptr : nullptr;
      NK_CHECK(nw::ApplyHeld(nullptr, rows, want_s.ptr, held));
      NK_CHECK((nw::ApplyWideBf16<true, 2>(nullptr, rows, want_s.ptr, {d_read.ptr, d_norm.ptr, as_panel(want_x)},
                                           shortcut(want_sc), d_e_bf16.ptr, more, next)));
      poison_all();
      NK_CHECK(nw::ApplyWideTwoUpdates(nullptr, rows, cand_s.ptr, {d_read.ptr, d_norm.ptr, as_panel(cand_xr)},
                                       shortcut(cand_sc), d_e_bf16.ptr, more, next, held));
      NK_CHECK(hipDeviceSynchronize());
      CheckBitwiseWithCanary(cand_s, want_s.Get(), s_elems, "Two updates: streams");
      CheckBitwiseWithCanary(cand_xr, want_x.Get(), p_elems, "Two updates: x");
      if (pair) CheckBitwiseWithCanary(cand_sc, want_sc.Get(), p_elems, "Two updates: shortcut");
    }
  };

  for (int rows : {65, 127, 128, 129, 256, 257, 512, 540, 8192}) {
    for (bool extra : {false, true}) {
      check_bcd(rows, extra, false);
      check_bcd(rows, extra, true);
    }
  }
  std::printf("PASS Designs B+C, D1, D2 and the held updates (G2/G4/G8, extra, q_norm, aligned+unaligned rows=65..8192)\n");
}

void RunBench8192() {
  constexpr int rows = 8192, kWidth = kWideWidth;
  std::printf("\n=== ARM2 MICROBENCH @ rows=%d (1 chunk; multiply x2 for 16K) ===\n", rows);
  r::Random rng;
  r::WideFixture x(rows);
  rng.init(x);
  std::vector<uint16_t> s_bf16(x.streams.size()), u_bf16(x.update.size()), e_bf16(x.extra.size());
  for (size_t i = 0; i < s_bf16.size(); ++i) s_bf16[i] = format::Bfloat(x.streams[i]);
  for (size_t i = 0; i < u_bf16.size(); ++i) {
    u_bf16[i] = format::Bfloat(x.update[i]);
    e_bf16[i] = format::Bfloat(x.extra[i]);
  }
  Buffer<float> d_read(x.read), d_read2(x.read2), d_write(x.write), d_ret(x.retention);
  Buffer<uint16_t> d_norm(x.norm), d_norm2(x.norm2), d_qw(x.norm), d_qb(x.norm2);
  Buffer<float> d_u_f(x.update), d_e_f(x.extra), d_out_a(size_t(rows) * kWidth), d_out_b(size_t(rows) * kWidth);
  Buffer<float> d_temp(size_t(rows) * kWidth);
  Buffer<uint16_t> d_s(s_bf16), d_u_b(u_bf16), d_e_b(e_bf16);
  Buffer<uint16_t> d_p1(size_t(rows) * kWidth), d_p2(size_t(rows) * kWidth);
  Buffer<uint16_t> d_p3(size_t(rows) * kWidth), d_p4(size_t(rows) * kWidth);
  Buffer<WideFactors> d_factors(1);
  PrepareWide<<<1, 32>>>(d_read.ptr, d_read2.ptr, d_write.ptr, d_ret.ptr, d_factors.ptr);
  NK_CHECK(hipGetLastError());
  const WideFactors f = d_factors.Get()[0];

  // 1. Design A Diagnosis: TileProduct FP32 vs BF16 on all 4 producer shapes.
  std::printf("--- 1. TileProduct Producer FP32 vs BF16 (rows=%d) ---\n", rows);
  for (auto [label, n, k, mult16k] : {
           std::tuple{"GDP w.out  (3072x1536, R128)", 3072, 1536, 64},
           std::tuple{"MoE w.up   (3072x 768, R128)", 3072, 768, 56},
           std::tuple{"DSA/Sh w2  (3072x4096, R256)", 3072, 4096, 72},
           std::tuple{"Dense w2  (3072x12288, R256)", 3072, 12288, 8}}) {
    Buffer<uint16_t> px(size_t(rows) * k), tw(size_t(n) * k);
    NK_CHECK(hipMemset(px.ptr, 0x3c, size_t(rows) * k * 2));
    NK_CHECK(hipMemset(tw.ptr, 0x3c, size_t(n) * k * 2));
    const double t_fp32 = TimeKernelMs([&] {
      NK_CHECK(g64::MultiplyPanel<true>(px.ptr, tw.ptr, d_out_a.ptr, n, k, rows));
    });
    const double t_bf16 = TimeKernelMs([&] {
      NK_CHECK(crucible::nemochonk::kernels::native_tile::MultiplyBf16(px.ptr, tw.ptr, d_p1.ptr, n, k, rows));
    });
    std::printf("  %-29s FP32=%.3f ms  BF16=%.3f ms  delta=%+.3f ms  (x%2d @16K = %+.1f ms)\n",
                label, t_fp32, t_bf16, t_bf16 - t_fp32, mult16k, (t_bf16 - t_fp32) * mult16k);
  }

  // 2. Design A Diagnosis: Wide FP32 vs BF16 across modes.
  std::printf("--- 2. Wide Consumer FP32 vs BF16 (rows=%d) ---\n", rows);
  {
    const double w1_fp32 = TimeKernelMs([&] {
      NK_CHECK(ApplyWide<false>(nullptr, rows, d_s.ptr, {d_read.ptr, d_norm.ptr, d_out_a.ptr}, {},
                                {d_u_f.ptr, nullptr, d_write.ptr, d_ret.ptr}, f));
    });
    const double w1_bf16 = TimeKernelMs([&] {
      NK_CHECK(nw::ApplyWideBf16<false>(nullptr, rows, d_s.ptr, {d_read.ptr, d_norm.ptr, d_out_a.ptr}, {},
                                        d_u_b.ptr, nullptr, f));
    });
    std::printf("  Wide 1-out Row (no extra)    FP32=%.3f ms  BF16=%.3f ms  delta=%+.3f ms\n",
                w1_fp32, w1_bf16, w1_bf16 - w1_fp32);

    const double w2e_fp32 = TimeKernelMs([&] {
      NK_CHECK(ApplyWide<false>(nullptr, rows, d_s.ptr, {d_read.ptr, d_norm.ptr, d_out_a.ptr},
                                {d_read2.ptr, d_norm2.ptr, d_out_b.ptr},
                                {d_u_f.ptr, d_e_f.ptr, d_write.ptr, d_ret.ptr}, f));
    });
    const double w2e_bf16 = TimeKernelMs([&] {
      NK_CHECK(nw::ApplyWideBf16<false>(nullptr, rows, d_s.ptr, {d_read.ptr, d_norm.ptr, d_out_a.ptr},
                                        {d_read2.ptr, d_norm2.ptr, d_out_b.ptr}, d_u_b.ptr, d_e_b.ptr, f));
    });
    std::printf("  Wide 2-out Row (+extra)      FP32=%.3f ms  BF16=%.3f ms  delta=%+.3f ms\n",
                w2e_fp32, w2e_bf16, w2e_bf16 - w2e_fp32);

    WideRead pa{d_read.ptr, d_norm.ptr, reinterpret_cast<float*>(d_p1.ptr)};
    WideRead pb{d_read2.ptr, d_norm2.ptr, reinterpret_cast<float*>(d_p2.ptr)};
    const double wp_fp32 = TimeKernelMs([&] {
      NK_CHECK(ApplyWide<true>(nullptr, rows, d_s.ptr, pa, pb, {d_u_f.ptr, d_e_f.ptr, d_write.ptr, d_ret.ptr}, f));
    });
    const double wp_bf16_g2 = TimeKernelMs([&] {
      NK_CHECK((nw::ApplyWideBf16<true, 2>(nullptr, rows, d_s.ptr, pa, pb, d_u_b.ptr, d_e_b.ptr, f)));
    });
    const double wp_bf16_g4 = TimeKernelMs([&] {
      NK_CHECK((nw::ApplyWideBf16<true, 4>(nullptr, rows, d_s.ptr, pa, pb, d_u_b.ptr, d_e_b.ptr, f)));
    });
    std::printf("  Wide 2-out Panel (+extra)    FP32=%.3f ms  BF16-G2=%.3f (%+.3f)  BF16-G4=%.3f (%+.3f)\n",
                wp_fp32, wp_bf16_g2, wp_bf16_g2 - wp_fp32, wp_bf16_g4, wp_bf16_g4 - wp_fp32);
  }

  // 3. Designs B & C: Wide(row) + PackInput<3072,true> vs WideSinglePanel (G2/G4/G8).
  std::printf("--- 3. Designs B & C (32 layers x2=64 @16K): Wide+PackPrep vs Fused ---\n");
  {
    const double stock_bc = TimeKernelMs([&] {
      NK_CHECK(nw::ApplyWideBf16<false>(nullptr, rows, d_s.ptr, {d_read.ptr, d_norm.ptr, d_out_a.ptr}, {},
                                        d_u_b.ptr, nullptr, f));
      NK_CHECK((g64::PackInput<kWidth, true>(d_out_a.ptr, d_p1.ptr, rows)));
    });
    WideRead pa{d_read.ptr, d_norm.ptr, reinterpret_cast<float*>(d_p1.ptr)};
    auto bench_bc = [&]<int G, int B>(const char* name) {
      const double t = TimeKernelMs([&] {
        NK_CHECK((nw::ApplyWideSinglePanel<true, true, G, B>(nullptr, rows, d_s.ptr, pa, d_u_b.ptr, nullptr, f)));
      });
      std::printf("  %-14s %.3f ms vs %.3f ms  delta=%+.3f ms  (x64 @16K = %+.1f ms)\n",
                  name, t, stock_bc, t - stock_bc, (t - stock_bc) * 64.0);
    };
    bench_bc.template operator()<2, 2>("BC G2 B2");
    bench_bc.template operator()<4, 2>("BC G4 B2");
    bench_bc.template operator()<4, 4>("BC G4 B4");
    bench_bc.template operator()<8, 2>("BC G8 B2");
    bench_bc.template operator()<8, 4>("BC G8 B4");
  }

  {
    const WideRead pa{d_read.ptr, d_norm.ptr, reinterpret_cast<float*>(d_p1.ptr)};
    const WideRead pb{d_read2.ptr, d_norm2.ptr, reinterpret_cast<float*>(d_p2.ptr)};
    const double both = TimeKernelMs([&] {
      NK_CHECK((nw::ApplyWideSinglePanel<true, true, 2, 2>(nullptr, rows, d_s.ptr, pa, d_u_b.ptr, nullptr, f)));
      NK_CHECK((nw::ApplyWideBf16<true, 2>(nullptr, rows, d_s.ptr, pa, pb, d_u_b.ptr, d_e_b.ptr, f)));
    });
    const double held = TimeKernelMs([&] {
      NK_CHECK(nw::ApplyWideHoldPanel(nullptr, rows, d_s.ptr, pa, d_u_b.ptr, f));
      NK_CHECK(nw::ApplyWideTwoUpdates(nullptr, rows, d_s.ptr, pa, pb, d_u_b.ptr, d_e_b.ptr, f, {d_u_b.ptr, f}));
    });
    std::printf("  Two passes: %.3f ms, with a held update %.3f ms (%+.3f)\n", both, held, held - both);
  }

  // 4. Design D1: DSA shortcut panel (8 layers x2=16 @16K).
  std::printf("--- 4. Design D1 (8 layers x2=16 @16K): Wide(2-row)+PackShortcut vs Fused ---\n");
  {
    const double stock_d1 = TimeKernelMs([&] {
      NK_CHECK(nw::ApplyWideBf16<false>(nullptr, rows, d_s.ptr, {d_read.ptr, d_norm.ptr, d_out_a.ptr},
                                        {d_read2.ptr, d_norm2.ptr, d_out_b.ptr}, d_u_b.ptr, d_e_b.ptr, f));
      NK_CHECK((g64::PackInput<kWidth, false>(d_out_b.ptr, d_p2.ptr, rows)));
    });
    WideRead ra{d_read.ptr, d_norm.ptr, d_out_a.ptr};
    WideRead rb{d_read2.ptr, d_norm2.ptr, reinterpret_cast<float*>(d_p2.ptr)};
    auto bench_d1 = [&]<int G, int B>(const char* name) {
      const double t = TimeKernelMs([&] {
        NK_CHECK((nw::ApplyWideShortcutPanel<true, G, B>(nullptr, rows, d_s.ptr, ra, rb, d_u_b.ptr, d_e_b.ptr, f)));
      });
      std::printf("  %-14s %.3f ms vs %.3f ms  delta=%+.3f ms  (x16 @16K = %+.1f ms)\n",
                  name, t, stock_d1, t - stock_d1, (t - stock_d1) * 16.0);
    };
    bench_d1.template operator()<2, 2>("D1 G2 B2");
    bench_d1.template operator()<4, 2>("D1 G4 B2");
    bench_d1.template operator()<8, 2>("D1 G8 B2");
  }

  // 5. Design D2: DSA 4-panel fusion (8 layers x2=16 @16K).
  std::printf("--- 5. Design D2 (8 layers x2=16 @16K): Wide+4xPack+QNorm vs Fused 4-Panel ---\n");
  {
    const double stock_d2 = TimeKernelMs([&] {
      NK_CHECK(nw::ApplyWideBf16<false>(nullptr, rows, d_s.ptr, {d_read.ptr, d_norm.ptr, d_out_a.ptr},
                                        {d_read2.ptr, d_norm2.ptr, d_out_b.ptr}, d_u_b.ptr, d_e_b.ptr, f));
      NK_CHECK((g64::PackInput<kWidth, false>(d_out_b.ptr, d_p3.ptr, rows)));
      NK_CHECK((g64::PackInput<kWidth, true>(d_out_a.ptr, d_p1.ptr, rows)));
      NK_CHECK((g64::PackInput<kWidth, false>(d_out_a.ptr, d_p2.ptr, rows)));
      crucible::nemochonk::GpuOps::Norm(d_temp.ptr, d_out_a.ptr, d_qw.ptr, d_qb.ptr, rows, kWidth, false);
      NK_CHECK((g64::PackInput<kWidth, true>(d_temp.ptr, d_p4.ptr, rows)));
    });
    nw::DsaPanelOutputs out{d_p1.ptr, d_p2.ptr, d_p3.ptr, d_p4.ptr, d_qw.ptr, d_qb.ptr};
    auto bench_d2 = [&]<int G>(const char* name) {
      const double t = TimeKernelMs([&] {
        NK_CHECK((nw::ApplyWideDsaPanels<true, G>(nullptr, rows, d_s.ptr, {d_read.ptr, d_norm.ptr, nullptr},
                                                  {d_read2.ptr, d_norm2.ptr, nullptr}, d_u_b.ptr, d_e_b.ptr, f,
                                                  out, true)));
      });
      std::printf("  %-14s %.3f ms vs %.3f ms  delta=%+.3f ms  (x16 @16K = %+.1f ms)\n",
                  name, t, stock_d2, t - stock_d2, (t - stock_d2) * 16.0);
    };
    bench_d2.template operator()<2>("D2 4-panel G2");
    bench_d2.template operator()<4>("D2 4-panel G4");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = (argc == 2 && std::strcmp(argv[1], "--bench") == 0);
  CheckHuffmanBf16Producer<1536>();
  CheckHuffmanBf16Producer<768>();
  CheckMx8Bf16AndPreparedProducers();
  CheckAllWideFusions();
  if (bench) RunBench8192();
  NK_CHECK(hipDeviceSynchronize());
  std::printf("ALL NATIVE WIDE FUSION GPU PARITY CHECKS PASSED\n");
  return 0;
}
