// CPU unit tests for Architecture 3 Phase 4 persistent 40-WG decode block
// (engine/layers/persistent_decode.h): config validation, 256-byte scratch
// alignment, uint32_t generation wraparound safety, analytical math checks,
// and bit-exact equivalence between unfused 4-stage and fused 48-layer CPU
// reference execution.
#include "../engine/layers/persistent_decode.h"
#include "../engine/layers/persistent_gdn.h"

#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace crucible;
using namespace crucible::persistent_decode;

namespace {

struct TestRng {
  uint64_t state = 0x9e3779b97f4a7c15ull;
  uint64_t NextU64() {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545f4914f6cdd1dull;
  }
  float Uniform(float lo, float hi) {
    const double u = double(NextU64() >> 11) * (1.0 / double(1ull << 53));
    return float(lo + (hi - lo) * u);
  }
};

struct LayerFixtureHost {
  std::vector<float> hc_read_w;       // [L][kWide]
  std::vector<float> hc_read_alpha;   // [L][kStreams]
  std::vector<float> rms_weight;      // [L][kHidden]
  std::vector<float> hc_mix_mat;      // [L][kStreams * kStreams]
  std::vector<float> hc_post_scale;   // [L][kStreams]
  std::vector<float> sublayer_delta;  // [L][kHidden]

  void Init(int num_layers, TestRng& rng) {
    hc_read_w.resize(size_t(num_layers) * kWide);
    hc_read_alpha.resize(size_t(num_layers) * kStreams);
    rms_weight.resize(size_t(num_layers) * kHidden);
    hc_mix_mat.resize(size_t(num_layers) * kStreams * kStreams);
    hc_post_scale.resize(size_t(num_layers) * kStreams);
    sublayer_delta.resize(size_t(num_layers) * kHidden);

    for (float& v : hc_read_w) v = rng.Uniform(0.75f, 1.25f);
    for (float& v : hc_read_alpha) v = rng.Uniform(0.2f, 1.4f);
    for (float& v : rms_weight) v = rng.Uniform(0.8f, 1.2f);
    for (int l = 0; l < num_layers; ++l) {
      float* m = hc_mix_mat.data() + size_t(l) * kStreams * kStreams;
      for (int s0 = 0; s0 < kStreams; ++s0) {
        for (int s1 = 0; s1 < kStreams; ++s1) {
          m[s0 * kStreams + s1] = (s0 == s1) ? rng.Uniform(0.85f, 1.05f) : rng.Uniform(-0.08f, 0.08f);
        }
      }
    }
    for (float& v : hc_post_scale) v = rng.Uniform(0.1f, 0.4f);
    for (float& v : sublayer_delta) v = rng.Uniform(-0.15f, 0.15f);
  }

  PersistentDecodeLayerViews Views(int num_layers) const {
    return PersistentDecodeLayerViews{
        hc_read_w.data(),
        hc_read_alpha.data(),
        rms_weight.data(),
        hc_mix_mat.data(),
        hc_post_scale.data(),
        sublayer_delta.data(),
        num_layers,
    };
  }
};

}  // namespace

int main() {
  int checks = 0;

  // 1. Default config and deadlock-prevention bounds validation.
  {
    const PersistentDecodeConfig cfg{};
    assert(cfg.num_workgroups == kPersistentMaxWorkgroups);
    assert(cfg.num_workgroups == kHidden / 64);
    assert(cfg.threads_per_wg == kPersistentThreadsPerWg);
    assert(cfg.threads_per_wg == 256);
    assert(cfg.hidden == kHidden);
    assert(cfg.streams == kStreams);
    assert(cfg.num_layers == kLayers);
    assert(cfg.Validate() == PersistentDecodeStatus::kOk);

    PersistentDecodeConfig bad_wgs_zero = cfg;
    bad_wgs_zero.num_workgroups = 0;
    assert(bad_wgs_zero.Validate() == PersistentDecodeStatus::kInvalidWorkgroups);

    PersistentDecodeConfig bad_wgs_over = cfg;
    bad_wgs_over.num_workgroups = kPersistentMaxWorkgroups + 1;
    assert(bad_wgs_over.Validate() == PersistentDecodeStatus::kExceedsResidentWorkgroups);

    PersistentDecodeConfig bad_threads = cfg;
    bad_threads.threads_per_wg = 128;
    assert(bad_threads.Validate() == PersistentDecodeStatus::kInvalidThreadsPerWg);

    PersistentDecodeConfig bad_div = cfg;
    bad_div.num_workgroups = kPersistentMaxWorkgroups - 3;
    assert(bad_div.Validate() == PersistentDecodeStatus::kHiddenNotDivisible);

    PersistentDecodeConfig bad_layers = cfg;
    bad_layers.num_layers = 0;
    assert(bad_layers.Validate() == PersistentDecodeStatus::kInvalidLayers);

    PersistentDecodeConfig bad_streams = cfg;
    bad_streams.streams = 2;
    assert(bad_streams.Validate() == PersistentDecodeStatus::kInvalidStreams);

    // W12-H1 regression: reject sub-40 workgroup counts and non-kHidden widths
    // that would undersize scratch relative to the 40-WG kHidden kernel geometry.
    PersistentDecodeConfig bad_wgs_20 = cfg;
    bad_wgs_20.num_workgroups = kPersistentMaxWorkgroups / 2;
    assert(bad_wgs_20.Validate() == PersistentDecodeStatus::kInvalidWorkgroups);
    assert(PersistentDecodeScratchBytes(bad_wgs_20) == 0);

    PersistentDecodeConfig bad_hidden_1280 = cfg;
    bad_hidden_1280.hidden = 1280;
    assert(bad_hidden_1280.Validate() == PersistentDecodeStatus::kHiddenNotDivisible);
    assert(PersistentDecodeScratchBytes(bad_hidden_1280) == 0);

    checks += 9;
  }

  // 2. Scratch layout alignment (256-byte sectors) and non-overlap.
  {
    const PersistentDecodeConfig cfg{};
    const PersistentDecodeScratchLayout lay = ComputePersistentDecodeScratchLayout(cfg);
    const size_t total = PersistentDecodeScratchBytes(cfg);
    assert(total == lay.total_bytes);
    assert(total > 0);
    assert((lay.barrier_offset % 256) == 0);
    assert((lay.partial_ss_offset % 256) == 0);
    assert((lay.hc_mixed_offset % 256) == 0);
    assert((lay.partial_rms_offset % 256) == 0);
    assert((lay.norm_out_offset % 256) == 0);
    assert((lay.h_scratch_offset % 256) == 0);
    assert((lay.total_bytes % 256) == 0);

    // Strictly ascending non-overlapping ranges.
    assert(lay.barrier_offset + 3 * sizeof(uint32_t) <= lay.partial_ss_offset);
    assert(lay.partial_ss_offset + size_t(cfg.num_workgroups) * cfg.streams * sizeof(float) <= lay.hc_mixed_offset);
    assert(lay.hc_mixed_offset + size_t(cfg.hidden) * sizeof(float) <= lay.partial_rms_offset);
    assert(lay.partial_rms_offset + size_t(cfg.num_workgroups) * sizeof(float) <= lay.norm_out_offset);
    assert(lay.norm_out_offset + size_t(cfg.hidden) * sizeof(float) <= lay.h_scratch_offset);
    assert(lay.h_scratch_offset + size_t(cfg.streams) * cfg.hidden * sizeof(float) <= lay.total_bytes);

    // Invalid config yields 0 bytes and null scratch views.
    PersistentDecodeConfig bad = cfg;
    bad.num_workgroups = 41;
    assert(PersistentDecodeScratchBytes(bad) == 0);
    assert(BindPersistentDecodeScratch(nullptr, cfg).partial_ss == nullptr);

    alignas(256) std::vector<uint8_t> raw_buf(total + 256, 0);
    uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(raw_buf.data()) + 255u) & ~uintptr_t(255u);
    const PersistentDecodeScratchViews sv =
        BindPersistentDecodeScratch(reinterpret_cast<void*>(aligned_addr), cfg);
    assert(sv.barrier.count != nullptr && sv.barrier.gen != nullptr && sv.barrier.error != nullptr);
    assert(sv.barrier.expected_wgs == static_cast<uint32_t>(kPersistentMaxWorkgroups));
    assert((reinterpret_cast<uintptr_t>(sv.partial_ss) % 256) == 0);
    assert((reinterpret_cast<uintptr_t>(sv.hc_mixed) % 256) == 0);
    assert((reinterpret_cast<uintptr_t>(sv.partial_rms) % 256) == 0);
    assert((reinterpret_cast<uintptr_t>(sv.norm_out) % 256) == 0);
    assert((reinterpret_cast<uintptr_t>(sv.h_scratch) % 256) == 0);
    assert(BindPersistentDecodeScratch(reinterpret_cast<void*>(aligned_addr), bad).partial_ss ==
           nullptr);
    checks += 4;
  }

  // 3. Generation wraparound safety across 0xFFFFFFFFu -> 0u.
  {
    assert(!GenerationReached(0u, 1u));
    assert(GenerationReached(1u, 1u));
    assert(GenerationReached(2u, 1u));
    assert(!GenerationReached(0xFFFFFFFEu, 0xFFFFFFFFu));
    assert(GenerationReached(0xFFFFFFFFu, 0xFFFFFFFFu));
    assert(!GenerationReached(0xFFFFFFFFu, 0u));
    assert(GenerationReached(0u, 0u));
    assert(GenerationReached(1u, 0u));
    assert(!GenerationReached(0u, 1u));
    assert(GenerationReached(0x7FFFFFFFu, 0u));
    assert(!GenerationReached(0x80000000u, 0u));

    // Simulate 10,000 barriers starting near UINT32_MAX to verify wraparound progression.
    uint32_t gen = 0xFFFFFE00u;
    for (int step = 0; step < 10000; ++step) {
      const uint32_t target = gen + 1u;
      assert(!GenerationReached(gen, target));
      gen = target;
      assert(GenerationReached(gen, target));
    }
    assert(gen == (0xFFFFFE00u + 10000u));
    checks += 2;
  }

  // 4. Analytical check on a known 1-layer constant input.
  {
    LayerFixtureHost fx;
    fx.hc_read_w.assign(kWide, 1.0f);
    fx.hc_read_alpha.assign(kStreams, 1.0f);
    fx.rms_weight.assign(kHidden, 1.0f);
    fx.hc_mix_mat.assign(kStreams * kStreams, 0.0f);
    for (int s = 0; s < kStreams; ++s) fx.hc_mix_mat[s * kStreams + s] = 1.0f;  // identity
    fx.hc_post_scale.assign(kStreams, 0.5f);
    fx.sublayer_delta.assign(kHidden, 2.0f);

    std::vector<float> H(kWide, 3.0f);
    std::vector<float> norm_out(kHidden, 0.0f);
    PersistentDecodeHcBlockCpuRef(H.data(), fx.Views(1), norm_out.data());

    // For constant H = 3.0:
    //   inv_h = 1 / sqrt(9 + 1e-6) ~= 1/3 -> ns[s] ~= 1.0 -> hc_mixed ~= 1.0
    //   inv_rms = 1 / sqrt(1 + 1e-6) ~= 1.0 -> norm_out ~= 1.0
    //   H_out = 3.0 + 0.5 * (1.0 + 2.0) = 4.5
    for (int d = 0; d < kHidden; ++d) {
      assert(std::fabs(norm_out[d] - 1.0f) < 1e-5f);
    }
    for (int i = 0; i < kWide; ++i) {
      assert(std::fabs(H[i] - 4.5f) < 1e-5f);
    }
    checks += 1;
  }

  // 5. Bit-exact CPU equivalence between unfused 4-stage and fused 48-layer reference.
  {
    TestRng rng;
    for (int num_layers : {1, 2, 7, kLayers}) {
      LayerFixtureHost fx;
      fx.Init(num_layers, rng);
      std::vector<float> H_init(kWide);
      for (float& v : H_init) v = rng.Uniform(-1.5f, 1.5f);

      std::vector<float> H_fused = H_init;
      std::vector<float> norm_fused(kHidden, 0.0f);
      PersistentDecodeHcBlockCpuRef(H_fused.data(), fx.Views(num_layers), norm_fused.data());

      // Unfused 4-stage per-layer reference (matches the 4*L separate launches).
      std::vector<float> H_unfused = H_init;
      std::vector<float> partial_ss(size_t(kPersistentMaxWorkgroups) * kStreams, 0.0f);
      std::vector<float> hc_mixed(kHidden, 0.0f);
      std::vector<float> partial_rms(kPersistentMaxWorkgroups, 0.0f);
      std::vector<float> norm_unfused(kHidden, 0.0f);
      std::vector<float> H_scratch(kWide, 0.0f);

      const PersistentDecodeLayerViews views = fx.Views(num_layers);
      for (int l = 0; l < num_layers; ++l) {
        HcReadReduceCpuRef(H_unfused.data(), partial_ss.data());
        HcReadMixRmsReduceCpuRef(H_unfused.data(), partial_ss.data(),
                                 views.hc_read_w + size_t(l) * kWide,
                                 views.hc_read_alpha + size_t(l) * kStreams,
                                 hc_mixed.data(), partial_rms.data());
        RmsNormHcMixCpuRef(H_unfused.data(), hc_mixed.data(), partial_rms.data(),
                           views.rms_weight + size_t(l) * kHidden,
                           views.hc_mix_mat + size_t(l) * kStreams * kStreams,
                           norm_unfused.data(), H_scratch.data());
        ResidualWriteBackCpuRef(H_scratch.data(), norm_unfused.data(),
                                views.sublayer_delta + size_t(l) * kHidden,
                                views.hc_post_scale + size_t(l) * kStreams,
                                H_unfused.data());
      }

      for (int i = 0; i < kWide; ++i) {
        assert(std::isfinite(H_fused[i]));
      }
      for (int d = 0; d < kHidden; ++d) {
        assert(std::isfinite(norm_fused[d]));
      }
      assert(std::memcmp(H_fused.data(), H_unfused.data(), size_t(kWide) * sizeof(float)) == 0);
      assert(std::memcmp(norm_fused.data(), norm_unfused.data(), size_t(kHidden) * sizeof(float)) == 0);
      ++checks;
    }
  }

  // 6. CRUCIBLE_PERSISTENT_DECODE switch parsing and deadlock-free eligibility fallback rules.
  {
    unsetenv("CRUCIBLE_PERSISTENT_DECODE");
    assert(!PersistentDecodeSwitchOn());
    setenv("CRUCIBLE_PERSISTENT_DECODE", "", 1);
    assert(!PersistentDecodeSwitchOn());
    setenv("CRUCIBLE_PERSISTENT_DECODE", "0", 1);
    assert(!PersistentDecodeSwitchOn());
    setenv("CRUCIBLE_PERSISTENT_DECODE", "1", 1);
    assert(PersistentDecodeSwitchOn());
    for (const char* bad : {"2", "true", "yes", "on", " 1"}) {
      setenv("CRUCIBLE_PERSISTENT_DECODE", bad, 1);
      bool threw = false;
      try { (void)PersistentDecodeSwitchOn(); } catch (const std::invalid_argument&) { threw = true; }
      assert(threw);
    }
    unsetenv("CRUCIBLE_PERSISTENT_DECODE");

    // Grid sizing: 36 WGs when lookahead=4, 40 when lookahead=0, 32 when lookahead=8, 0 when <16 WGs remain.
    assert(PersistentHcQ8GridWgs(4, 40) == 36);
    assert(PersistentHcQ8GridWgs(0, 40) == 40);
    assert(PersistentHcQ8GridWgs(8, 40) == 32);
    assert(PersistentHcQ8GridWgs(24, 40) == 16);
    assert(PersistentHcQ8GridWgs(25, 40) == 0);
    assert(PersistentHcQ8GridWgs(-1, 40) == 0);
    assert(PersistentHcQ8GridWgs(0, 0) == 0);

    // Eligibility guard: requires enabled, !overlap_active, R in 1..16, q8 weights, and >=16 co-resident WGs.
    assert(!PersistentHcQ8Eligible(false, 1, true, 0, 40));
    assert(!PersistentHcQ8Eligible(true, 0, true, 0, 40));
    assert(!PersistentHcQ8Eligible(true, kPersistentHcQ8Rows + 1, true, 0, 40));
    assert(!PersistentHcQ8Eligible(true, 1, false, 0, 40));
    assert(!PersistentHcQ8Eligible(true, 1, true, -1, 40));
    assert(!PersistentHcQ8Eligible(true, 1, true, 25, 40));
    assert(!PersistentHcQ8Eligible(true, 1, true, 0, 40, /*overlap_active=*/true));
    assert(!PersistentHcQ8Eligible(true, 4, true, 4, 40, /*overlap_active=*/true));
    for (int R : {1, 2, 3, 4, 5, 8, 12, 16}) {
      assert(PersistentHcQ8Eligible(true, R, true, 0, 40, /*overlap_active=*/false));
      assert(PersistentHcQ8Eligible(true, R, true, 4, 40, /*overlap_active=*/false));
      assert(PersistentHcQ8Eligible(true, R, true, 8, 40, /*overlap_active=*/false));
    }
    checks += 3;
  }

  // 7. Bit-exact CPU equivalence between unfused HcQ8Dots + HcQ8Mix and fused PersistentHcQ8 across R=1..8,
  //    grid_wgs={16, 32, 36, 40}, M={256, 260}, with poisoned dead rows 260..271 in tile 16.
  if constexpr (kHidden == 2048) {
    TestRng rng;
    std::vector<float> H(size_t(kPersistentHcQ8MaxRows) * kWide);
    for (float& v : H) v = rng.Uniform(-1.5f, 1.5f);
    std::vector<float> w1(kWide);
    for (float& v : w1) v = rng.Uniform(0.75f, 1.25f);

    for (int M : {kRank, kRank + kStreams}) {
      const bool has_post = (M > kRank);
      const size_t fn_bytes = Hc8Bytes(M, kWide, kHc8FnGroup);
      const size_t up_bytes = Hc8Bytes(kWide, kRank, kHc8UpGroup);
      std::vector<uint8_t> fnq(fn_bytes, 0), upq(up_bytes, 0);
      for (size_t i = 0; i < Hc8ScaleOffset(M, kWide); ++i)
        fnq[i] = static_cast<uint8_t>(rng.NextU64() & 0xffu);
      for (size_t i = 0; i < Hc8ScaleOffset(kWide, kRank); ++i)
        upq[i] = static_cast<uint8_t>(rng.NextU64() & 0xffu);
      auto* fn_sc = reinterpret_cast<_Float16*>(fnq.data() + Hc8ScaleOffset(M, kWide));
      for (size_t i = 0; i < Hc8Tiles(M) * 16 * (kWide / kHc8FnGroup); ++i)
        fn_sc[i] = static_cast<_Float16>(rng.Uniform(0.0005f, 0.002f));
      // Poison zero-padded dead rows m >= M (rows 260..271 in tile 16) with NaN scales to prove they are skipped.
      if (M < int(Hc8Tiles(M) * 16)) {
        const uint16_t qnan16 = 0x7e00u;
        for (int m = M; m < int(Hc8Tiles(M) * 16); ++m) {
          for (int g = 0; g < kWide / kHc8FnGroup; ++g) {
            std::memcpy(&fn_sc[size_t(m) * (kWide / kHc8FnGroup) + g], &qnan16, 2);
          }
        }
      }
      auto* up_sc = reinterpret_cast<_Float16*>(upq.data() + Hc8ScaleOffset(kWide, kRank));
      for (size_t i = 0; i < size_t(kWide) * (kRank / kHc8UpGroup); ++i)
        up_sc[i] = static_cast<_Float16>(rng.Uniform(0.001f, 0.005f));

      for (int R : {1, 2, 3, 4, 5, 8}) {
        std::vector<float> x_unfused(size_t(R) * kHidden, 0.0f);
        std::vector<float> post_unfused(size_t(R) * kStreams, 0.0f);
        std::vector<float> part(size_t(4 * kStreams * kPersistentHcQ8Rows) * kPersistentHcQ8Pad, 0.0f);
        std::vector<float> pss(size_t(4 * kStreams * kPersistentHcQ8Rows), 0.0f);

        HcQ8DotsCpuRef(fnq.data(), M, H.data(), R, part.data(), pss.data());
        HcQ8MixCpuRef(upq.data(), w1.data(), part.data(), pss.data(), M, H.data(), R, x_unfused.data(),
                      has_post ? post_unfused.data() : nullptr);

        for (int grid_wgs : {16, 32, 36, 40}) {
          std::vector<float> x_fused(size_t(R) * kHidden, 0.0f);
          std::vector<float> post_fused(size_t(R) * kStreams, 0.0f);
          PersistentHcQ8CpuRef(fnq.data(), upq.data(), w1.data(), M, H.data(), R, x_fused.data(),
                               has_post ? post_fused.data() : nullptr, grid_wgs);

          for (float v : x_fused) assert(std::isfinite(v));
          assert(std::memcmp(x_fused.data(), x_unfused.data(), size_t(R) * kHidden * sizeof(float)) == 0);
          if (has_post) {
            for (float v : post_fused) assert(std::isfinite(v) && v > 0.0f && v < 2.0f);
            assert(std::memcmp(post_fused.data(), post_unfused.data(), size_t(R) * kStreams * sizeof(float)) == 0);
          }
        }
        ++checks;
      }
    }
  }

  // 8. The resident blocks of the persistent GDN kernel (persistent_gdn.h). Every block must reach the grid barrier, so a
  //    count that is too high never finishes. Both sides of each register and LDS boundary.
  {
    for (int registers = 1; registers <= 256; ++registers) {
      const int expected = registers <= 120 ? 80 : registers <= 168 ? 60 : registers <= 240 ? 40 : 20;
      assert(PersistentGdnResidentBlocks(registers, 16 << 10) == expected);
    }
    assert(PersistentGdnResidentBlocks(120, 32 << 10) == 80);
    assert(PersistentGdnResidentBlocks(120, (32 << 10) + 1) == 60);
    assert(PersistentGdnResidentBlocks(168, 64 << 10) == 40);
    assert(PersistentGdnResidentBlocks(168, (128 << 10) + 1) == 0);
    for (const int registers : {257, INT_MAX}) assert(PersistentGdnResidentBlocks(registers, 0) == 0);  // no wave has so many
    checks += 3;
  }

  std::cout << "persistent_decode: " << checks << " CPU checks PASS\n";
  return 0;
}
