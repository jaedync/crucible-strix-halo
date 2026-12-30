// Pure host/device policy, layout math, and reference helpers for 2-bit EXL3 lm_head screening
// (CRUCIBLE_HEAD_SCREEN). Zero HIP dependency when included from pure CPU unit tests.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace crucible {

inline constexpr int kHeadScreenGroupSize = 64;
inline constexpr int kHeadScreenDimQwen4 = 32 * kHeadScreenGroupSize;
inline constexpr int kHeadScreenDimFlashNext = 40 * kHeadScreenGroupSize;
inline constexpr int kHeadScreenDimHy4Flash = 48 * kHeadScreenGroupSize;
inline constexpr int kHeadScreenMaxRows = 32;
inline constexpr int kHeadScreenMaxBlocks = 2048;  // 2048 * 128 = 262,144 >= 248,320
inline constexpr int kHeadScreenTopBGreedy = 32;   // 4,096 exact tokens (0/560 misses, 5.3x block-rank margin)
inline constexpr int kHeadScreenTopBSampled = 64;  // 8,192 exact tokens (99.92% top-20 recall, 0.00e+00 vendor KLD)
inline constexpr int kHeadScreenMaxTopB = 64;
inline constexpr int kHeadScreenSplits = 4;
inline constexpr int kHeadScreenMaxShortlistK = 64;
inline constexpr float kHeadScreenMaxShortlistMargin = 8.0f;
// Keep >= 1 GiB free UMA headroom above the screen allocation so tight memory configs auto-disable cleanly.
inline constexpr size_t kHeadScreenMinHeadroomBytes = 1024ull << 20;

template <class Specs>
constexpr bool HeadScreenCanSelect(const Specs& specs, int rows) {
  for (int r = 0; r < rows; ++r) {
    if (specs.k[r] > kHeadScreenMaxShortlistK || !(specs.margin[r] <= kHeadScreenMaxShortlistMargin)) return false;
  }
  return true;
}

enum class HeadScreenHint : uint8_t {
  kTopK = 0,    // Default: rescore top-64 128-token blocks (8,192 exact tokens)
  kGreedy = 1,  // Greedy decode: rescore top-32 128-token blocks (4,096 exact tokens)
  kExact = 2,   // Native projection. Only the full logits permit a certified support screen.
};

// The offline cache includes the head digest. A missing or stale cache selects the full head.
inline const char* RabitqPath(const char* raw) {
  return raw && std::strncmp(raw, "v2:", 3) == 0 && raw[3] ? raw + 3 : nullptr;
}

// Runtime CRUCIBLE_HEAD_SCREEN policy:
//   - CRUCIBLE_EXACT=1 forces disabled unconditionally, while still validating invalid switch text.
//   - unset, "", "auto", or "1" enables Q2 or native support screening in numerics mode B.
//   - "v2:<PCA file>" selects the RaBitQ path instead of either legacy screen.
//   - "0" disables screening.
inline bool ResolveHeadScreenMode(const char* raw, bool exact) {
  if (!raw || !*raw || RabitqPath(raw) || std::strcmp(raw, "auto") == 0 || std::strcmp(raw, "1") == 0) {
    return !exact;
  }
  if (std::strcmp(raw, "0") == 0) {
    return false;
  }
  throw std::invalid_argument("CRUCIBLE_HEAD_SCREEN must be 0, 1, auto, or v2:<PCA file>");
}

// Only the K6 Hy4.1 head has a 3072-wide rescore specialization.
constexpr bool HeadScreenSupportsLinear(int I, int O, int K, int front_s) {
  if (I == kHeadScreenDimHy4Flash) return O == 120832 && K == 6 && front_s == 1;
  return (I == kHeadScreenDimQwen4 || I == kHeadScreenDimFlashNext) && O >= 128 && (O % 128) == 0 &&
         (O / 128) <= kHeadScreenMaxBlocks && front_s == 1 && (K == 5 || K == 6 || K == 7 || K == 8);
}

constexpr int HeadScreenTopBForHint(HeadScreenHint hint) {
  return hint == HeadScreenHint::kGreedy ? kHeadScreenTopBGreedy : kHeadScreenTopBSampled;
}

constexpr HeadScreenHint CombineHeadScreenHint(HeadScreenHint a, HeadScreenHint b) {
  if (a == HeadScreenHint::kExact || b == HeadScreenHint::kExact) return HeadScreenHint::kExact;
  if (a == HeadScreenHint::kTopK || b == HeadScreenHint::kTopK) return HeadScreenHint::kTopK;
  return HeadScreenHint::kGreedy;
}

template <class EngineT>
struct ScopedHeadScreenHint {
  EngineT& engine;
  HeadScreenHint prev = HeadScreenHint::kTopK;
  bool active = false;
  ScopedHeadScreenHint(EngineT& e, HeadScreenHint hint) : engine(e) {
    if constexpr (requires { e.SetHeadScreenHint(hint); }) {
      prev = e.SetHeadScreenHint(hint);
      active = true;
    }
  }
  ~ScopedHeadScreenHint() {
    if constexpr (requires { engine.SetHeadScreenHint(prev); }) {
      if (active) (void)engine.SetHeadScreenHint(prev);
    }
  }
  ScopedHeadScreenHint(const ScopedHeadScreenHint&) = delete;
  ScopedHeadScreenHint& operator=(const ScopedHeadScreenHint&) = delete;
};

// Permanent device weight footprint (2-bit words + fp16 group-64 scales) in bytes.
constexpr size_t HeadScreenWeightBytes(int I, int O) {
  const size_t groups = static_cast<size_t>(I / kHeadScreenGroupSize);
  const size_t words = static_cast<size_t>(O) * groups * 16u;    // uint4 (16 B) per 64-elem group
  const size_t scales = static_cast<size_t>(O) * groups * 2u;    // fp16 (2 B) per 64-elem group
  return words + scales;
}

// Per-workspace scratch bytes (maxima + chosen + rescored + partial + done + x_saved).
constexpr size_t HeadScreenScratchBytes(int I, int O) {
  const size_t n_blocks = static_cast<size_t>(O / 128);
  const size_t maxima = static_cast<size_t>(kHeadScreenMaxRows) * n_blocks * sizeof(float);
  const size_t chosen = static_cast<size_t>(kHeadScreenMaxRows) * kHeadScreenMaxTopB * sizeof(int);
  const size_t rescored = static_cast<size_t>(kHeadScreenMaxRows) * kHeadScreenMaxTopB * 128u * sizeof(float);
  const size_t partial =
      static_cast<size_t>(kHeadScreenMaxRows) * kHeadScreenMaxTopB * kHeadScreenSplits * 128u * sizeof(float);
  const size_t done = static_cast<size_t>(kHeadScreenMaxRows) * kHeadScreenMaxTopB * sizeof(unsigned);
  const size_t x_saved = static_cast<size_t>(kHeadScreenMaxRows) * static_cast<size_t>(I) * sizeof(float);
  return maxima + chosen + rescored + partial + done + x_saved;
}

constexpr size_t HeadScreenErrorBytes(int I, int O, bool confidence) {
  return confidence && I == kHeadScreenDimQwen4 ? size_t(O / 128) * sizeof(float) : 0;
}

constexpr size_t HeadScreenTotalBytes(int I, int O, bool confidence = false) {
  return HeadScreenWeightBytes(I, O) + HeadScreenScratchBytes(I, O) + HeadScreenErrorBytes(I, O, confidence);
}

constexpr bool HeadScreenFitsMemory(size_t device_free, size_t host_free, size_t needed_bytes) {
  const size_t avail = device_free < host_free ? device_free : host_free;
  return avail >= needed_bytes + kHeadScreenMinHeadroomBytes;
}

// Front-ordered tile-paired index: [gp][tile][half*16 + r16], where
//   tile = row / 16, r16 = row % 16, gp = grp / 2, half = grp % 2.
constexpr size_t HeadScreenFrontIndex(int row, int grp, int O) {
  const size_t n_tiles = static_cast<size_t>(O >> 4);
  const size_t tile = static_cast<size_t>(row >> 4);
  const size_t r16 = static_cast<size_t>(row & 15);
  const size_t gp = static_cast<size_t>(grp >> 1);
  const size_t half = static_cast<size_t>(grp & 1);
  return (gp * n_tiles + tile) * 32u + half * 16u + r16;
}

// Host reference 2-bit uniform group-64 quantizer matching BuildHeadScreenQ2Kernel bit-for-bit.
inline void HeadScreenQuantGroup64Ref(const float* src64, uint32_t out_w4[4], _Float16& out_scale) {
  float amax = 0.0f;
  for (int c = 0; c < 64; ++c) amax = std::max(amax, std::fabs(src64[c]));
  float best_s = 0.0f;
  float best_err = std::numeric_limits<float>::infinity();
  if (amax > 0.0f && std::isfinite(amax)) {
    for (int k = 0; k < 16; ++k) {
      const float s = static_cast<float>(static_cast<_Float16>(amax / 1.5f * (1.0f - 0.03f * static_cast<float>(k))));
      if (!(s > 0.0f)) continue;
      const float inv_s = 1.0f / s;
      float err = 0.0f;
      for (int c = 0; c < 64; ++c) {
        const float xv = src64[c];
        const float qv = std::clamp(std::nearbyint(xv * inv_s + 1.5f), 0.0f, 3.0f);
        const float d = xv - (qv - 1.5f) * s;
        err += d * d;
      }
      if (err < best_err) {
        best_err = err;
        best_s = s;
      }
    }
  }
  out_w4[0] = out_w4[1] = out_w4[2] = out_w4[3] = 0u;
  const float inv_best = best_s > 0.0f ? (1.0f / best_s) : 0.0f;
  for (int c = 0; c < 64; ++c) {
    const uint32_t qv =
        best_s > 0.0f ? static_cast<uint32_t>(std::clamp(std::nearbyint(src64[c] * inv_best + 1.5f), 0.0f, 3.0f)) : 2u;
    const int pair = c >> 1;
    const int wi = pair >> 3;
    const int jj = pair & 7;
    const int sh = (c & 1) * 16 + jj * 2;
    out_w4[wi] |= qv << sh;
  }
  out_scale = static_cast<_Float16>(best_s);
}

// Host reference dequantized dot product for one 64-element group.
inline float HeadScreenDotGroup64Ref(const uint32_t w4[4], _Float16 scale, const _Float16* x64) {
  float part = 0.0f;
  for (int c = 0; c < 64; ++c) {
    const int pair = c >> 1;
    const int wi = pair >> 3;
    const int jj = pair & 7;
    const int sh = (c & 1) * 16 + jj * 2;
    const uint32_t qv = (w4[wi] >> sh) & 3u;
    part += (static_cast<float>(qv) - 1.5f) * static_cast<float>(x64[c]);
  }
  return part * static_cast<float>(scale);
}

// Deterministic block ordering matching SelectTopBBlocksKernel (larger finite maximum wins; ties to lower block ID;
// NaN sorts last).
inline bool HeadScreenBlockBefore(float a, int ia, float b, int ib) {
  const float x = (a == a) ? a : -std::numeric_limits<float>::infinity();
  const float y = (b == b) ? b : -std::numeric_limits<float>::infinity();
  return x > y || (x == y && ia < ib);
}

}  // namespace crucible
