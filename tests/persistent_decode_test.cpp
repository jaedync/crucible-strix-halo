// CPU unit tests for Architecture 3 Phase 4 persistent 40-WG decode block
// (engine/layers/persistent_decode.h): config validation, 256-byte scratch
// alignment, uint32_t generation wraparound safety, analytical math checks,
// and bit-exact equivalence between unfused 4-stage and fused 48-layer CPU
// reference execution.
#include "../engine/layers/persistent_decode.h"

#include <cassert>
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
    assert(cfg.num_workgroups == 40);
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
    bad_div.num_workgroups = 37;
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
    bad_wgs_20.num_workgroups = 20;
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
    assert(sv.barrier.expected_wgs == 40u);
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

  std::cout << "persistent_decode: " << checks << " CPU checks PASS\n";
  return 0;
}
