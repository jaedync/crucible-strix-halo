// SPDX-License-Identifier: Apache-2.0
// Standalone gfx1151 GPU parity test for native prefill expert kernels (Design A/B/C).
// Verifies bitwise equality against stock PackedW1 + PackedW2 + MixNorm + PackInput<768>
// with 0xa5 poison canaries, special IEEE edge cases, and rows 1,16,31,127,128,129,257,8192.
#include "kernel_fixture.h"
#include "w2_fixture.h"
#include "../../engine/model/nemochonk/kernels/native_experts.h"
#include "../../engine/model/nemochonk/kernels/sparse_decode.h"
#include "../../engine/model/nemochonk/ops.h"
#ifndef HIP_OK
#define HIP_OK(x) NK_CHECK(x)
#endif
namespace crucible::nemochonk::gpu { namespace k = kernels; }
#include "../../engine/model/nemochonk/fused_mixture.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace crucible::nemochonk;
using namespace crucible::nemochonk::kernels;
namespace ne = crucible::nemochonk::kernels::native_experts;
using fixture::Buffer;

namespace {
std::mt19937 rng(20261224);

template <class T>
void Poison(const Buffer<T>& buf) {
  NK_CHECK(hipMemset(buf.ptr, 0xa5, buf.n * sizeof(T)));
}

template <class T>
void CheckBitwiseWithCanary(const Buffer<T>& out, const std::vector<T>& ref, size_t count, const char* label) {
  const auto got = out.Get();
  if (count > ref.size() || count >= got.size()) {
    std::fprintf(stderr, "FAIL %s bad sizes count=%zu ref=%zu got=%zu\n", label, count, ref.size(), got.size());
    std::exit(1);
  }
  if (std::memcmp(got.data(), ref.data(), count * sizeof(T)) != 0) {
    for (size_t i = 0; i < count; ++i) {
      if (std::memcmp(&got[i], &ref[i], sizeof(T)) != 0) {
        std::fprintf(stderr, "FAIL %s at i=%zu: got=0x%04x expected=0x%04x\n", label, i,
                     unsigned(got[i]), unsigned(ref[i]));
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

struct ExpertWeightsFixture {
  static constexpr int kExpCount = 32;  // distinct weight sets recycled across 512 expert IDs
  static constexpr size_t kWBytes = size_t(kInner) * kLatent / 2;
  Buffer<uint8_t> w1_buf, w2_buf;
  Buffer<uint32_t> s1_buf, s2_buf;
  Buffer<const uint8_t*> table;
  std::vector<size_t> s1_off, s2_off;

  ExpertWeightsFixture()
      : w1_buf(size_t(kExpCount) * kWBytes),
        w2_buf(size_t(kExpCount) * kWBytes),
        s1_buf(size_t(kExpCount) * (kInner * 2 + 4096)),
        s2_buf(size_t(kExpCount) * (6144 + 4096)),
        table(4 * kExperts) {
    std::vector<uint8_t> w1_all(w1_buf.n), w2_all(w2_buf.n);
    std::vector<uint32_t> s1_all(s1_buf.n, 0), s2_all(s2_buf.n, 0);
    const size_t s1_stride = kInner * 2 + 4096;
    const size_t s2_stride = 6144 + 4096;
    for (int e = 0; e < kExpCount; ++e) {
      std::vector<uint8_t> raw1(kWBytes), raw2(kWBytes);
      for (auto& b : raw1) b = uint8_t(rng());
      for (auto& b : raw2) b = uint8_t(rng());
      // Convert W2 to column-major stored order.
      auto col2 = w2_test::ColumnMajor(raw2);
      std::memcpy(w1_all.data() + size_t(e) * kWBytes, raw1.data(), kWBytes);
      std::memcpy(w2_all.data() + size_t(e) * kWBytes, col2.data(), kWBytes);

      // Include palette values, escapes, and subnormal exponents (0, 1).
      std::vector<uint8_t> e1(w2::kScaleCodes), e2(w2::kScaleCodes);
      for (auto& x : e1) x = (rng() % 500) ? uint8_t(119 + rng() % 4) : uint8_t((rng() % 7) ? 100 + rng() % 26 : rng() % 3);
      for (auto& x : e2) x = (rng() % 500) ? uint8_t(119 + rng() % 4) : uint8_t((rng() % 7) ? 100 + rng() % 26 : rng() % 3);
      auto p1 = expert_scales::Pack<false>(e1);
      auto p2 = expert_scales::Pack<true>(w2::OrderScales(e2));
      if (p1.size() > s1_stride || p2.size() > s2_stride) {
        std::fprintf(stderr, "scale stride too small\n");
        std::exit(1);
      }
      std::memcpy(s1_all.data() + size_t(e) * s1_stride, p1.data(), p1.size() * 4);
      std::memcpy(s2_all.data() + size_t(e) * s2_stride, p2.data(), p2.size() * 4);
    }
    NK_CHECK(hipMemcpy(w1_buf.ptr, w1_all.data(), w1_all.size(), hipMemcpyHostToDevice));
    NK_CHECK(hipMemcpy(w2_buf.ptr, w2_all.data(), w2_all.size(), hipMemcpyHostToDevice));
    NK_CHECK(hipMemcpy(s1_buf.ptr, s1_all.data(), s1_all.size() * 4, hipMemcpyHostToDevice));
    NK_CHECK(hipMemcpy(s2_buf.ptr, s2_all.data(), s2_all.size() * 4, hipMemcpyHostToDevice));

    std::vector<const uint8_t*> ptrs(4 * kExperts);
    for (int e = 0; e < kExperts; ++e) {
      int k = e % kExpCount;
      ptrs[e] = w1_buf.ptr + size_t(k) * kWBytes;
      ptrs[kExperts + e] = reinterpret_cast<const uint8_t*>(s1_buf.ptr + size_t(k) * s1_stride);
      ptrs[2 * kExperts + e] = w2_buf.ptr + size_t(k) * kWBytes;
      ptrs[3 * kExperts + e] = reinterpret_cast<const uint8_t*>(s2_buf.ptr + size_t(k) * s2_stride);
    }
    NK_CHECK(hipMemcpy(table.ptr, ptrs.data(), ptrs.size() * sizeof(void*), hipMemcpyHostToDevice));
  }
};

// Test Design A.4 edge cases directly on PrefillMixNormPanel vs stock MixNorm + PackInput<768>:
// NaN, +Inf, -Inf, -0.0f, +0.0f, subnormals/denormals, BF16 max finite overflow, tie-to-even.
void CheckMixNormEdgeCases() {
  constexpr int rows = 31;  // non-multiple of 8 and 128 to exercise tail padding too
  const int padded = g64::PanelRows(rows);
  std::vector<float> h_x_fp32(size_t(rows) * kTop * kLatent, 0.f);
  std::vector<uint16_t> h_x_bf16_stored(size_t(rows) * kTop * kLatent, 0);
  std::vector<float> h_w(size_t(rows) * kTop, 0.316f);
  std::vector<uint16_t> h_gain(kLatent);
  for (int c = 0; c < kLatent; ++c) h_gain[c] = format::Bfloat(0.5f + float(c % 17) * 0.125f);

  const uint32_t special_f32[] = {
      0x00000000u,  // +0.0f
      0x80000000u,  // -0.0f
      0x00000001u,  // smallest FP32 subnormal -> rounds to 0
      0x00008000u,  // BF16 subnormal tie to even -> 0x0000
      0x00008001u,  // just above tie -> 0x0001 (smallest BF16 subnormal)
      0x00018000u,  // tie to odd -> rounds up to 0x0002
      0x80008001u,  // negative BF16 subnormal
      0x007f8000u,  // subnormal -> min normal
      0x3f808000u,  // 1.0 + tie to even
      0x3f818000u,  // 1.0 + ULP + tie to even
      0x7f7f7fffu,  // largest finite BF16
      0x7f7f8000u,  // overflows to +Inf on BF16 round
      0x7f800000u,  // +Inf
      0xff800000u,  // -Inf
      0x7fc00000u,  // canonical qNaN
      0x7fc12345u,  // payload qNaN
      0x7f800001u,  // sNaN
  };

  for (int r = 0; r < rows; ++r) {
    for (int e = 0; e < kTop; ++e) {
      h_w[r * kTop + e] = (r == 2) ? 0.0f : (0.1f + 0.07f * e) * ((r == 3 && e % 2) ? -1.f : 1.f);
      for (int c = 0; c < kLatent; ++c) {
        float v = 0.f;
        if (r == 0) {
          v = (int(rng() % 4097) - 2048) * 0x1p-10f;
        } else if (r == 1) {
          // Pure -0.0f row
          v = -0.0f;
        } else if (r == 2) {
          // Mix of denormals and tie-to-even values
          v = std::bit_cast<float>(special_f32[(e * 13 + c) % 11]);
        } else if (r == 3) {
          // Overflow to Inf
          v = std::bit_cast<float>(special_f32[10 + ((e + c) % 4)]);
        } else if (r == 4 && e == 5 && c == 137) {
          // Single qNaN with payload
          v = std::bit_cast<float>(special_f32[15]);
        } else if (r == 5 && e == 2 && c == 511) {
          // Single sNaN
          v = std::bit_cast<float>(special_f32[16]);
        } else if (r == 6 && c % 19 == 0) {
          // Mix of +Inf and -Inf
          v = std::bit_cast<float>(special_f32[12 + ((e + c) & 1)]);
        } else {
          v = (int(rng() % 2049) - 1024) * 0x1p-9f;
        }
        h_x_fp32[(size_t(r) * kTop + e) * kLatent + c] = v;
      }
    }
  }
  // Convert h_x_fp32 to BF16 in stored W2 order: stored[at] = format::Bfloat(fp32[w2::Row(at)]).
  for (int r = 0; r < rows; ++r) {
    for (int e = 0; e < kTop; ++e) {
      const float* src = h_x_fp32.data() + (size_t(r) * kTop + e) * kLatent;
      uint16_t* dst = h_x_bf16_stored.data() + (size_t(r) * kTop + e) * kLatent;
      for (int at = 0; at < kLatent; ++at) {
        dst[at] = format::Bfloat(src[w2::Row(at)]);
      }
    }
  }

  Buffer<float> d_x32(h_x_fp32), d_w(h_w), d_mix(size_t(rows) * kLatent);
  Buffer<uint16_t> d_x16(h_x_bf16_stored), d_gain(h_gain);
  Buffer<uint16_t> ref_panel(size_t(padded) * kLatent);
  Buffer<uint16_t> got_panel(size_t(padded) * kLatent + 512);

  // Stock reference: MixAndNormalize -> PackInput<768>
  gpu::MixAndNormalize(d_mix.ptr, d_x32.ptr, d_w.ptr, d_gain.ptr, rows);
  NK_CHECK(g64::PackInput<kLatent>(d_mix.ptr, ref_panel.ptr, rows));
  const auto ref_host = ref_panel.Get();

  // Candidate: PrefillMixNormPanelLaunch
  Poison(got_panel);
  NK_CHECK(ne::PrefillMixNormPanelLaunch(d_x16.ptr, d_w.ptr, d_gain.ptr, got_panel.ptr, rows));
  CheckBitwiseWithCanary(got_panel, ref_host, size_t(padded) * kLatent, "PrefillMixNormPanel.edge_cases");
  std::puts("PASS PrefillMixNormPanel edge cases (NaN, +/-Inf, -0.0, denormals, overflow, ties, tail padding)");
}

void CheckEndToEndRows(const ExpertWeightsFixture& wf, const Buffer<uint16_t>& d_act, int rows) {
  const int slots = rows * kTop;
  const int padded = g64::PanelRows(rows);
  const int bound = TileBound<128>(slots);

  // Skewed realistic expert distribution + padding routes (-1) + small tiles (1..8, 9..16, 17..32) + wide tiles (>128).
  std::vector<int> h_ids(slots);
  for (int i = 0; i < slots; ++i) {
    if (i % 97 == 0) {
      h_ids[i] = -1;  // padding route
    } else if (i % 5 == 0) {
      h_ids[i] = int(rng() % 8);  // hot experts -> multi-tile (>128, >256 rows)
    } else if (i % 5 == 1) {
      h_ids[i] = 8 + int(rng() % 64);  // medium experts
    } else {
      h_ids[i] = 72 + int(rng() % (kExperts - 72));  // sparse/narrow experts (1..32 routes)
    }
  }
  std::vector<float> h_down(size_t(rows) * kLatent);
  for (float& v : h_down) {
    // PrepareInput rounds to BF16; store already-BF16 values like RouteAndPrepare produces.
    v = format::Expand(format::Bfloat((int(rng() % 2049) - 1024) * 0x1p-10f));
  }
  std::vector<float> h_w(slots);
  for (float& v : h_w) v = 0.1f + 0.05f * float(rng() % 10);
  std::vector<uint16_t> h_gain(kLatent);
  for (auto& g : h_gain) g = format::Bfloat(0.75f + 0.01f * float(rng() % 50));

  Buffer<int> d_ids(h_ids), d_perm(slots), d_ord(slots);
  Buffer<Tile> d_tiles(bound);
  Buffer<float> d_down(h_down), d_w(h_w);
  Buffer<uint16_t> d_gain(h_gain);
  Buffer<uint16_t> d_mid(size_t(slots) * kInner);
  Buffer<float> d_out32(size_t(slots) * kLatent), d_mix(size_t(rows) * kLatent);
  Buffer<uint16_t> ref_panel(size_t(padded) * kLatent);

  // Stock pipeline: GroupRoutes -> GroupInput -> brief::First -> sparse::Prompt -> MixAndNormalize -> PackInput<768>
  NK_CHECK((GroupRoutes<false, 128>(d_ids.ptr, slots, d_tiles.ptr, d_perm.ptr, d_ord.ptr, nullptr)));
  auto* d_gx = reinterpret_cast<uint16_t*>(d_out32.ptr);
  linear::GroupInput<<<(slots * (kLatent / 8) + 255) / 256, 256>>>(d_down.ptr, d_gx, d_perm.ptr, slots);
  NK_CHECK(hipGetLastError());
  NK_CHECK(brief::First(wf.table.ptr, d_tiles.ptr, d_gx, d_mid.ptr, d_act.ptr, slots, rows));
  NK_CHECK(sparse::Prompt(wf.table.ptr, d_tiles.ptr, d_perm.ptr, d_mid.ptr, d_out32.ptr, slots, rows));
  gpu::MixAndNormalize(d_mix.ptr, d_out32.ptr, d_w.ptr, d_gain.ptr, rows);
  NK_CHECK(g64::PackInput<kLatent>(d_mix.ptr, ref_panel.ptr, rows));
  const auto ref_host = ref_panel.Get();

  // Candidate pipeline: PrefillExpertsAndMixPanel (with poison canaries on both expert_out16 and panel_out)
  Buffer<uint16_t> d_out16(size_t(slots) * kLatent + 512);
  Buffer<uint16_t> got_panel(size_t(padded) * kLatent + 512);
  Poison(d_out16);
  Poison(got_panel);
  NK_CHECK(ne::PrefillExpertsAndMixPanel(wf.table.ptr, d_ids.ptr, d_w.ptr, d_gain.ptr, d_down.ptr,
                                         d_mid.ptr, d_out16.ptr, got_panel.ptr, d_act.ptr,
                                         d_tiles.ptr, d_perm.ptr, d_ord.ptr, rows));
  const std::string tag = "PrefillExpertsAndMixPanel rows=" + std::to_string(rows);
  CheckBitwiseWithCanary(got_panel, ref_host, size_t(padded) * kLatent, tag.c_str());

  // Also check d_out16 canary wasn't overrun.
  const auto out16_host = d_out16.Get();
  const auto* bytes = reinterpret_cast<const uint8_t*>(out16_host.data());
  for (size_t i = size_t(slots) * kLatent * sizeof(uint16_t); i < out16_host.size() * sizeof(uint16_t); ++i) {
    if (bytes[i] != 0xa5) {
      std::fprintf(stderr, "FAIL %s expert_out16 canary overrun at byte %zu\n", tag.c_str(), i);
      std::exit(1);
    }
  }
  std::printf("PASS %s (bitwise + canary)\n", tag.c_str());
}
}  // namespace

int main() {
  CheckMixNormEdgeCases();
  ExpertWeightsFixture wf;
  Buffer<uint16_t> d_act(linear::kActivationCount);
  NK_CHECK(linear::InitActivationTable(d_act.ptr));
  // Also verify every tile width explicitly (1,2,4,8,9,16,17,32,33,48,64,65,96,127,128 + padding).
  {
    const std::vector<int> spans = {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 32, 33, 48, 63, 64, 65, 96, 127, 128};
    std::vector<int> h_ids;
    int exp = 0;
    for (int sp : spans) h_ids.insert(h_ids.end(), sp, exp++);
    h_ids.insert(h_ids.end(), 135, -1);  // forces >128 padding tiles (128 + 7)
    while (h_ids.size() % kTop != 0) h_ids.push_back(exp);
    const int rows = int(h_ids.size()) / kTop;
    const int slots = int(h_ids.size());
    const int padded = g64::PanelRows(rows);
    const int bound = TileBound<128>(slots);
    std::shuffle(h_ids.begin(), h_ids.end(), rng);
    std::vector<float> h_down(size_t(rows) * kLatent);
    for (float& v : h_down) v = format::Expand(format::Bfloat((int(rng() % 2049) - 1024) * 0x1p-10f));
    std::vector<float> h_w(slots, 0.25f);
    std::vector<uint16_t> h_gain(kLatent);
    for (auto& g : h_gain) g = format::Bfloat(0.875f);
    Buffer<int> d_ids(h_ids), d_perm(slots), d_ord(slots);
    Buffer<Tile> d_tiles(bound);
    Buffer<float> d_down(h_down), d_w(h_w), d_out32(size_t(slots) * kLatent), d_mix(size_t(rows) * kLatent);
    Buffer<uint16_t> d_gain(h_gain), d_mid(size_t(slots) * kInner), ref_panel(size_t(padded) * kLatent);
    NK_CHECK((GroupRoutes<false, 128>(d_ids.ptr, slots, d_tiles.ptr, d_perm.ptr, d_ord.ptr, nullptr)));
    auto* d_gx = reinterpret_cast<uint16_t*>(d_out32.ptr);
    linear::GroupInput<<<(slots * (kLatent / 8) + 255) / 256, 256>>>(d_down.ptr, d_gx, d_perm.ptr, slots);
    NK_CHECK(hipGetLastError());
    NK_CHECK(brief::First(wf.table.ptr, d_tiles.ptr, d_gx, d_mid.ptr, d_act.ptr, slots, rows));
    NK_CHECK(sparse::Prompt(wf.table.ptr, d_tiles.ptr, d_perm.ptr, d_mid.ptr, d_out32.ptr, slots, rows));
    gpu::MixAndNormalize(d_mix.ptr, d_out32.ptr, d_w.ptr, d_gain.ptr, rows);
    NK_CHECK(g64::PackInput<kLatent>(d_mix.ptr, ref_panel.ptr, rows));
    const auto ref_host = ref_panel.Get();
    Buffer<uint16_t> d_out16(size_t(slots) * kLatent + 512), got_panel(size_t(padded) * kLatent + 512);
    Poison(d_out16);
    Poison(got_panel);
    NK_CHECK(ne::PrefillExpertsAndMixPanel(wf.table.ptr, d_ids.ptr, d_w.ptr, d_gain.ptr, d_down.ptr,
                                           d_mid.ptr, d_out16.ptr, got_panel.ptr, d_act.ptr,
                                           d_tiles.ptr, d_perm.ptr, d_ord.ptr, rows));
    CheckBitwiseWithCanary(got_panel, ref_host, size_t(padded) * kLatent, "PrefillExpertsAndMixPanel.all_spans");
    std::puts("PASS PrefillExpertsAndMixPanel.all_spans (1..128 + wide padding, bitwise + canary)");
  }
  for (int rows : {1, 16, 31, 127, 128, 129, 257, 8192}) {
    CheckEndToEndRows(wf, d_act, rows);
  }
  std::puts("ALL NATIVE EXPERTS PARITY TESTS PASSED");
  return 0;
}
