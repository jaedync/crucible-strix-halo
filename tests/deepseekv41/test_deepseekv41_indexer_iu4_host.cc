// Host unit and numerical-recall test for the deepseek_v41 Wht128 iu4 Lightning Indexer (indexer_iu4.h).
// Verifies 4-bit two's-complement packing, scratch budget, fallback thresholds, exact causal/candidate masking,
// and top-K recall + score-mass capture on structured and channel-outlier distributions.
#include "../../engine/model/deepseekv41/indexer_iu4.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

namespace dsv = crucible::deepseekv41;

int g_failures = 0;

void Check(bool ok, const std::string& msg) {
  if (!ok) {
    ++g_failures;
    std::printf("FAIL: %s\n", msg.c_str());
  }
}

// Local orthonormal 128-point natural-order Sylvester Hadamard transform matching Wht128Dpp * kHadNorm.
// Lives strictly inside tests/ to keep engine/model/ clean of format-seam copies.
void HostWht128Orthonormal(float x[128]) {
  for (int stride = 1; stride < 128; stride <<= 1) {
    for (int base = 0; base < 128; base += stride * 2) {
      for (int i = 0; i < stride; ++i) {
        const float a = x[base + i];
        const float b = x[base + i + stride];
        x[base + i] = a + b;
        x[base + i + stride] = a - b;
      }
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  for (int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
}

uint32_t Pack8Int4Reference(const int q[8]) {
  uint32_t w = 0;
  for (int i = 0; i < 8; ++i) w |= static_cast<uint32_t>(q[i] & 0xF) << (4 * i);
  return w;
}

void TestBitPackingAndBudget() {
  // Exhaustive nibble packing across all 4 slots in uint16_t and matching Pack8Int4 (uint32_t I2 layout).
  for (int a = -7; a <= 7; ++a) {
    for (int b = -7; b <= 7; b += 2) {
      for (int c = -7; c <= 7; c += 3) {
        for (int d = -7; d <= 7; d += 3) {
          const uint16_t p = dsv::Iu4Pack4Nibbles(a, b, c, d);
          Check(dsv::Iu4UnpackNibble(p, 0) == a, "unpack nibble 0");
          Check(dsv::Iu4UnpackNibble(p, 1) == b, "unpack nibble 1");
          Check(dsv::Iu4UnpackNibble(p, 2) == c, "unpack nibble 2");
          Check(dsv::Iu4UnpackNibble(p, 3) == d, "unpack nibble 3");
        }
      }
    }
  }

  const int oct[8] = {-7, -3, -1, 0, 1, 4, 7, -6};
  const uint16_t lo = dsv::Iu4Pack4Nibbles(oct[0], oct[1], oct[2], oct[3]);
  const uint16_t hi = dsv::Iu4Pack4Nibbles(oct[4], oct[5], oct[6], oct[7]);
  const uint32_t word = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  Check(word == Pack8Int4Reference(oct), "little-endian I2 nibble word matches Pack8Int4");

  // Exact scratch footprint: rows=8, keys=1,048,576 -> 17,961,224 floats = 71,844,896 B (~68.52 MiB).
  const size_t floats_1m = dsv::Iu4IndexFloats(8, 1048576);
  Check(floats_1m == 17961224u, "Iu4IndexFloats(8, 1M) == 17961224");
  const size_t bytes_1m = floats_1m * sizeof(float);
  Check(bytes_1m == 71844896u, "Iu4Index bytes at 1M == 71844896 (68.52 MiB)");

  // Fits easily inside the 280 MiB PHASE_ATTN partial buffer (73,400,320 floats).
  constexpr size_t kAttnPart280MibFloats = (size_t(280) << 20) / sizeof(float);
  Check(dsv::UseIu4Index(4096, 8, 1048576, kAttnPart280MibFloats), "UseIu4Index accepts 1M inside 280 MiB");
  Check(!dsv::UseIu4Index(8, 8, 1048576, kAttnPart280MibFloats), "UseIu4Index rejects batch < 16");
  Check(!dsv::UseIu4Index(4096, 4, 1048576, kAttnPart280MibFloats), "UseIu4Index rejects rows < 8");
  Check(!dsv::UseIu4Index(4096, 8, 64, kAttnPart280MibFloats), "UseIu4Index rejects keys < 128");
  Check(!dsv::UseIu4Index(4096, 8, 1048576, floats_1m - 1), "UseIu4Index rejects undersized scratch");
  Check(dsv::UseIu4Index(16, 8, 128, dsv::Iu4IndexFloats(8, 128)), "UseIu4Index accepts exact threshold");

  // Fallback threshold guards.
  Check(!dsv::Iu4AmaxNeedsFallback(0.0f), "zero amax does not need fallback");
  Check(!dsv::Iu4AmaxNeedsFallback(1.0f), "unit amax does not need fallback");
  Check(!dsv::Iu4AmaxNeedsFallback(dsv::kIu4AmaxMin), "kIu4AmaxMin is accepted");
  Check(!dsv::Iu4AmaxNeedsFallback(dsv::kIu4AmaxMax), "kIu4AmaxMax is accepted");
  Check(dsv::Iu4AmaxNeedsFallback(dsv::kIu4AmaxMin * 0.5f), "below kIu4AmaxMin triggers fallback");
  Check(dsv::Iu4AmaxNeedsFallback(dsv::kIu4AmaxMax * 2.0f), "above kIu4AmaxMax triggers fallback");
  Check(dsv::Iu4AmaxNeedsFallback(-1.0f), "negative amax triggers fallback");
  Check(dsv::Iu4AmaxNeedsFallback(std::numeric_limits<float>::quiet_NaN()), "NaN triggers fallback");
  Check(dsv::Iu4AmaxNeedsFallback(std::numeric_limits<float>::infinity()), "+Inf triggers fallback");
  Check(dsv::Iu4AmaxNeedsFallback(-std::numeric_limits<float>::infinity()), "-Inf triggers fallback");

  // Orthonormality & involution check on local HostWht128Orthonormal.
  std::mt19937 rng(17);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  float u[128], v[128], hu[128], hv[128], hhu[128];
  double dot_orig = 0.0, dot_rot = 0.0;
  for (int i = 0; i < 128; ++i) {
    u[i] = nd(rng);
    v[i] = nd(rng);
    hu[i] = u[i];
    hv[i] = v[i];
    dot_orig += double(u[i]) * double(v[i]);
  }
  HostWht128Orthonormal(hu);
  HostWht128Orthonormal(hv);
  for (int i = 0; i < 128; ++i) {
    dot_rot += double(hu[i]) * double(hv[i]);
    hhu[i] = hu[i];
  }
  HostWht128Orthonormal(hhu);
  double max_inv_err = 0.0;
  for (int i = 0; i < 128; ++i) max_inv_err = std::max(max_inv_err, std::fabs(double(hhu[i]) - double(u[i])));
  Check(std::fabs(dot_orig - dot_rot) < 1e-4, "Wht128 preserves inner product");
  Check(max_inv_err < 1e-5, "Wht128 is an involution");
}

struct PackedHostIndex {
  std::vector<uint16_t> codes;  // [vectors * 32]
  std::vector<float> scales;    // [vectors]
  std::vector<int> fallback;    // [(cols + 7)/8 + rows]
};

PackedHostIndex HostPackIu4(const std::vector<float>& q, const std::vector<float>& k, int rows, int cols,
                            bool rotate_wht) {
  const int key_blocks = (cols + 7) / 8;
  const size_t vectors = static_cast<size_t>(rows) * 32u + static_cast<size_t>(cols);
  PackedHostIndex out;
  out.codes.assign(vectors * 32u, 0u);
  out.scales.assign(vectors, 0.0f);
  out.fallback.assign(static_cast<size_t>(key_blocks + rows), 0);

  auto pack_vec = [&](const float* src, size_t dst, int tile_idx) {
    float buf[128];
    bool bad = false;
    bool any_nonzero = false;
    for (int i = 0; i < 128; ++i) {
      buf[i] = src[i];
      if (!std::isfinite(buf[i])) bad = true;
      if (buf[i] != 0.0f) any_nonzero = true;
    }
    if (rotate_wht) HostWht128Orthonormal(buf);
    float amax = 0.0f;
    for (int i = 0; i < 128; ++i) {
      if (!std::isfinite(buf[i])) bad = true;
      amax = std::fmax(amax, std::fabs(buf[i]));
    }
    if (bad || (any_nonzero && amax == 0.0f) || dsv::Iu4AmaxNeedsFallback(amax)) {
      out.fallback[static_cast<size_t>(tile_idx)] = 1;
      out.scales[dst] = 0.0f;
      return;
    }
    const float scale = amax == 0.0f ? 0.0f : (amax * (1.0f / dsv::kIu4QMax));
    const float inv = amax == 0.0f ? 0.0f : (dsv::kIu4QMax / amax);
    out.scales[dst] = scale;
    for (int lane = 0; lane < 32; ++lane) {
      out.codes[dst * 32u + static_cast<size_t>(lane)] = dsv::Iu4Quantize4(&buf[lane * 4], inv);
    }
  };

  for (int c = 0; c < cols; ++c) pack_vec(&k[static_cast<size_t>(c) * 128u], static_cast<size_t>(c), c / 8);
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < 32; ++h) {
      const size_t qidx = static_cast<size_t>(r) * 32u + static_cast<size_t>(h);
      pack_vec(&q[qidx * 128u], static_cast<size_t>(cols) + qidx, key_blocks + r);
    }
  }
  return out;
}

std::vector<float> HostExactIndexScores(const std::vector<float>& q, const std::vector<float>& w,
                                        const std::vector<float>& k, const std::vector<int>& lengths,
                                        const std::vector<uint8_t>* mask, int rows, int cols, float scale) {
  std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols),
                         -std::numeric_limits<float>::infinity());
  for (int r = 0; r < rows; ++r) {
    const int len = std::min(cols, lengths[static_cast<size_t>(r)]);
    for (int c = 0; c < len; ++c) {
      const size_t off = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c);
      if (mask && !(*mask)[off]) continue;
      float acc = 0.0f;
      for (int h = 0; h < 32; ++h) {
        const float* qp = &q[(static_cast<size_t>(r) * 32u + static_cast<size_t>(h)) * 128u];
        const float* kp = &k[static_cast<size_t>(c) * 128u];
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) dot = std::fmaf(qp[d], kp[d], dot);
        if (dot > 0.0f) acc = std::fmaf(dot, w[static_cast<size_t>(r) * 32u + static_cast<size_t>(h)] * scale, acc);
      }
      out[off] = acc;
    }
  }
  return out;
}

std::vector<float> HostIu4IndexScores(const PackedHostIndex& packed, const std::vector<float>& q,
                                      const std::vector<float>& w, const std::vector<float>& k,
                                      const std::vector<int>& lengths, const std::vector<uint8_t>* mask,
                                      int rows, int cols, float scale) {
  const int key_blocks = (cols + 7) / 8;
  std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols),
                         -std::numeric_limits<float>::infinity());
  for (int r = 0; r < rows; ++r) {
    const int len = std::min(cols, lengths[static_cast<size_t>(r)]);
    for (int c = 0; c < len; ++c) {
      const size_t off = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c);
      if (mask && !(*mask)[off]) continue;
      if (packed.fallback[static_cast<size_t>(c / 8)] || packed.fallback[static_cast<size_t>(key_blocks + r)]) {
        float acc = 0.0f;
        for (int h = 0; h < 32; ++h) {
          const float* qp = &q[(static_cast<size_t>(r) * 32u + static_cast<size_t>(h)) * 128u];
          const float* kp = &k[static_cast<size_t>(c) * 128u];
          float dot = 0.0f;
          for (int d = 0; d < 128; ++d) dot = std::fmaf(qp[d], kp[d], dot);
          if (dot > 0.0f) acc = std::fmaf(dot, w[static_cast<size_t>(r) * 32u + static_cast<size_t>(h)] * scale, acc);
        }
        out[off] = acc;
        continue;
      }
      const float ks = packed.scales[static_cast<size_t>(c)];
      float total = 0.0f;
      for (int h = 0; h < 32; ++h) {
        const size_t qvec = static_cast<size_t>(cols) + static_cast<size_t>(r) * 32u + static_cast<size_t>(h);
        int dot = 0;
        for (int lane = 0; lane < 32; ++lane) {
          const uint16_t qa = packed.codes[qvec * 32u + static_cast<size_t>(lane)];
          const uint16_t kb = packed.codes[static_cast<size_t>(c) * 32u + static_cast<size_t>(lane)];
          for (int i = 0; i < 4; ++i) dot += dsv::Iu4UnpackNibble(qa, i) * dsv::Iu4UnpackNibble(kb, i);
        }
        const float val = static_cast<float>(dot) * (ks * packed.scales[qvec]);
        if (val > 0.0f) {
          total = std::fmaf(val, w[static_cast<size_t>(r) * 32u + static_cast<size_t>(h)] * scale, total);
        }
      }
      out[off] = total;
    }
  }
  return out;
}

struct RecallStats {
  double rec512 = 0.0;
  double rec2048 = 0.0;
  double mass2048 = 0.0;
};

RecallStats MeasureRecall(const std::vector<float>& exact, const std::vector<float>& approx, int rows, int cols) {
  auto topk_indices = [&](const float* scores, int k) {
    std::vector<int> idx(static_cast<size_t>(cols));
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
      if (scores[a] != scores[b]) return scores[a] > scores[b];
      return a < b;
    });
    idx.resize(static_cast<size_t>(k));
    return idx;
  };
  double sum_r512 = 0.0, sum_r2048 = 0.0, sum_mass = 0.0;
  for (int r = 0; r < rows; ++r) {
    const float* ex = &exact[static_cast<size_t>(r) * static_cast<size_t>(cols)];
    const float* ap = &approx[static_cast<size_t>(r) * static_cast<size_t>(cols)];
    for (int k : {512, 2048}) {
      const auto ex_top = topk_indices(ex, k);
      const auto ap_top = topk_indices(ap, k);
      std::vector<uint8_t> in_ex(static_cast<size_t>(cols), 0);
      double ex_mass = 0.0, ap_mass = 0.0;
      for (int i : ex_top) {
        in_ex[static_cast<size_t>(i)] = 1;
        ex_mass += std::max(0.0, static_cast<double>(ex[i]));
      }
      int hits = 0;
      for (int i : ap_top) {
        if (in_ex[static_cast<size_t>(i)]) ++hits;
        ap_mass += std::max(0.0, static_cast<double>(ex[i]));
      }
      const double rec = static_cast<double>(hits) / static_cast<double>(k);
      if (k == 512) {
        sum_r512 += rec;
      } else {
        sum_r2048 += rec;
        sum_mass += ex_mass > 0.0 ? (ap_mass / ex_mass) : 1.0;
      }
    }
  }
  return {sum_r512 / rows, sum_r2048 / rows, sum_mass / rows};
}

void TestRecallAndOutliers() {
  constexpr int rows = 8;
  constexpr int cols = 4096;
  const float w_scale = (1.0f / std::sqrt(128.0f)) * (1.0f / std::sqrt(32.0f));
  const std::vector<int> lengths(rows, cols);

  struct Case {
    const char* name;
    float k_outlier_gain;
    float q_outlier_gain;
    int outlier_channels;
    double min_rec512;
    double min_rec2048;
    double min_mass2048;
  };
  const Case cases[] = {
      {"structured_lowrank", 1.0f, 1.0f, 0, 0.980, 0.975, 0.999},
      {"aligned_outliers_10x", 10.0f, 10.0f, 2, 0.980, 0.975, 0.999},
      // Realistic single-channel nuisance outlier in keys: Wht128 keeps >= 0.980 rec@512 (top-12.5% selectivity
      // matching 2048/16K), >= 0.970 median-cut rec@2048, and >= 0.999 score-mass capture.
      {"nuisance_key_outlier_8x", 8.0f, 0.1f, 1, 0.980, 0.970, 0.999},
      // Extreme 2-channel 12x nuisance torture case: unrotated INT4 collapses (< 0.90) while Wht128 rescues +7pp.
      {"nuisance_key_outlier_12x_2ch", 12.0f, 0.1f, 2, 0.980, 0.960, 0.998},
  };

  for (int ci = 0; ci < 4; ++ci) {
    std::mt19937 rng(1000u + static_cast<unsigned>(ci) * 97u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(0.25f, 1.5f);

    // Structured low-rank basis (12 latent topics) + isotropic noise so top-K keys have realistic separation.
    constexpr int kTopics = 12;
    std::vector<float> basis(kTopics * 128);
    for (float& x : basis) x = nd(rng) * 0.5f;

    std::vector<float> k(static_cast<size_t>(cols) * 128u, 0.0f);
    std::vector<float> q(static_cast<size_t>(rows) * 32u * 128u, 0.0f);
    std::vector<float> w(static_cast<size_t>(rows) * 32u, 0.0f);

    for (int c = 0; c < cols; ++c) {
      const int t1 = c % kTopics;
      const int t2 = (c * 7 + 3) % kTopics;
      const float a1 = 0.6f + 0.8f * std::fabs(nd(rng));
      const float a2 = 0.35f * nd(rng);
      for (int d = 0; d < 128; ++d) {
        float v = a1 * basis[t1 * 128 + d] + a2 * basis[t2 * 128 + d] + 0.35f * nd(rng);
        if (d < cases[ci].outlier_channels) v *= cases[ci].k_outlier_gain;
        k[static_cast<size_t>(c) * 128u + static_cast<size_t>(d)] = v;
      }
    }
    for (int r = 0; r < rows; ++r) {
      const int pref_topic = r % kTopics;
      for (int h = 0; h < 32; ++h) {
        w[static_cast<size_t>(r) * 32u + static_cast<size_t>(h)] = wd(rng);
        const int ht = (pref_topic + (h % 3)) % kTopics;
        for (int d = 0; d < 128; ++d) {
          float v = 1.1f * basis[ht * 128 + d] + 0.3f * nd(rng);
          if (d < cases[ci].outlier_channels) v *= cases[ci].q_outlier_gain;
          q[(static_cast<size_t>(r) * 32u + static_cast<size_t>(h)) * 128u + static_cast<size_t>(d)] = v;
        }
      }
    }

    const auto exact = HostExactIndexScores(q, w, k, lengths, nullptr, rows, cols, w_scale);
    const auto pack_rot = HostPackIu4(q, k, rows, cols, /*rotate_wht=*/true);
    const auto pack_raw = HostPackIu4(q, k, rows, cols, /*rotate_wht=*/false);
    const auto scores_rot = HostIu4IndexScores(pack_rot, q, w, k, lengths, nullptr, rows, cols, w_scale);
    const auto scores_raw = HostIu4IndexScores(pack_raw, q, w, k, lengths, nullptr, rows, cols, w_scale);

    const auto st_rot = MeasureRecall(exact, scores_rot, rows, cols);
    const auto st_raw = MeasureRecall(exact, scores_raw, rows, cols);
    std::printf("  [%s] Wht128-iu4: rec@512=%.4f rec@2048=%.4f mass@2048=%.5f | unrotated-iu4: rec@512=%.4f rec@2048=%.4f\n",
                cases[ci].name, st_rot.rec512, st_rot.rec2048, st_rot.mass2048, st_raw.rec512, st_raw.rec2048);

    Check(st_rot.rec512 >= cases[ci].min_rec512, std::string(cases[ci].name) + " Wht128-iu4 rec@512");
    Check(st_rot.rec2048 >= cases[ci].min_rec2048, std::string(cases[ci].name) + " Wht128-iu4 rec@2048");
    Check(st_rot.mass2048 >= cases[ci].min_mass2048, std::string(cases[ci].name) + " Wht128-iu4 mass@2048");
    if (cases[ci].outlier_channels > 0) {
      Check(st_rot.rec512 > st_raw.rec512 && st_rot.rec2048 > st_raw.rec2048,
            std::string(cases[ci].name) + " Wht128 strictly beats unrotated iu4 on outliers");
    }
    if (ci == 3) {
      Check(st_rot.rec2048 > st_raw.rec2048 + 0.05 && st_raw.rec2048 < 0.90,
            "nuisance_key_outlier_12x_2ch proves unrotated iu4 collapses while Wht128 rescues > 5pp");
    }
  }
}

void TestCausalMaskAndFallback() {
  constexpr int rows = 8;
  constexpr int cols = 277;  // non-multiple of 8, 16, 32, and 256
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::vector<float> q(static_cast<size_t>(rows) * 32u * 128u);
  std::vector<float> k(static_cast<size_t>(cols) * 128u);
  std::vector<float> w(static_cast<size_t>(rows) * 32u, 0.5f);
  std::vector<uint8_t> mask(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  for (float& x : q) x = nd(rng);
  for (float& x : k) x = nd(rng);
  for (uint8_t& m : mask) m = static_cast<uint8_t>((rng() % 3) != 0);

  // Inject extreme, subnormal-flush, and non-finite tiles to exercise exact fallback isolation.
  k[static_cast<size_t>(19) * 128u + 7u] = 1e20f;                              // key block 2
  k[static_cast<size_t>(260) * 128u + 3u] = std::numeric_limits<float>::quiet_NaN();  // key block 32
  for (int d = 0; d < 128; ++d) k[static_cast<size_t>(100) * 128u + d] = 1e-20f;      // key block 12 (tiny)
  for (int d = 0; d < 128; ++d) k[static_cast<size_t>(140) * 128u + d] = 0.0f;
  k[static_cast<size_t>(140) * 128u + 0u] = 7.0e-45f;                                 // key block 17 (subnormal flush)
  q[(static_cast<size_t>(5) * 32u + 11u) * 128u + 4u] = std::numeric_limits<float>::infinity();  // query row 5

  const std::vector<int> lengths = {0, 1, 17, 255, 256, 257, cols, cols};
  const float scale = 0.015625f;
  const auto packed = HostPackIu4(q, k, rows, cols, /*rotate_wht=*/true);
  const int key_blocks = (cols + 7) / 8;

  Check(packed.fallback[2] == 1, "huge key block sets fallback");
  Check(packed.fallback[12] == 1, "tiny key block sets fallback");
  Check(packed.fallback[17] == 1, "subnormal-flush key block sets fallback");
  Check(packed.fallback[32] == 1, "NaN key block sets fallback");
  Check(packed.fallback[0] == 0 && packed.fallback[1] == 0, "clean key blocks keep fallback=0");
  Check(packed.fallback[static_cast<size_t>(key_blocks + 5)] == 1, "Inf query row sets fallback");
  Check(packed.fallback[static_cast<size_t>(key_blocks + 0)] == 0, "clean query row keeps fallback=0");

  const auto exact = HostExactIndexScores(q, w, k, lengths, &mask, rows, cols, scale);
  const auto got = HostIu4IndexScores(packed, q, w, k, lengths, &mask, rows, cols, scale);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const size_t off = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c);
      if (c >= lengths[static_cast<size_t>(r)] || !mask[off]) {
        Check(std::isinf(got[off]) && got[off] < 0.0f, "masked or out-of-range key is -inf");
      } else if (packed.fallback[static_cast<size_t>(c / 8)] || packed.fallback[static_cast<size_t>(key_blocks + r)]) {
        if (std::isnan(exact[off])) {
          Check(std::isnan(got[off]), "fallback preserves NaN");
        } else {
          Check(got[off] == exact[off], "fallback tile matches exact FP32");
        }
      }
    }
  }
}

}  // namespace

int main() {
  std::printf("test_deepseekv41_indexer_iu4_host: starting\n");
  TestBitPackingAndBudget();
  TestRecallAndOutliers();
  TestCausalMaskAndFallback();
  if (g_failures != 0) {
    std::printf("test_deepseekv41_indexer_iu4_host: FAILED (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("test_deepseekv41_indexer_iu4_host: ALL PASS\n");
  return 0;
}
