// Opt-in runtime abliteration (CRUCIBLE_ABLATE=FILE): host-side loading,
// validation and the CPU reference of the device write-back.
//
// For each listed sublayer the branch output y (the input of the
// hyper-connection write-back) becomes y - sum_r b_r * dot(y, a_r) before
// H[s] += post[s] * y (Rank-1 shape [W] or Rank-2 shape [2, W]).
//
// Format crucible.ablate.2 (Qwen4 Heretic, tools/qwen4_heretic_sidecar.py) adds three sites that one pair on y
// cannot carry:
//   abl_attn_in  a [rank, kMixerOutWidth] reads the output projection's input x:
//                y' = y - sum_r b_r * dot(x, a_r)      (AblateAttnInWriteRef / AblateAttnInWriteRankRef)
//   abl_routed   the pair(s) on the routed sum y - g * y_s
//   abl_shexp    the pair(s) on the shared expert output y_s (before its gate g)
//                y' = y - sum_r b_r dot(y - g y_s, a_r) - g sum_r b_s dot(y_s, a_s)
//                                                      (AblateMoeWriteRef / AblateMoeWriteRankRef)
// Format crucible.ablate.3 supports Rank-1 and Rank-2 zero-expert-touch sidecars (abl_attn, abl_attn_in, abl_mlp).
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ablation_core.h"
#include "../model/flashnext/geometry.h"

namespace crucible {

// Reviewed sidecars pinned by SHA-256. Each names the checkpoint geometry it was
// tuned on: routed expert K and LM-head K (3.05bpw_h5 is 3 and 5).
inline constexpr AblationPin kAblationPins[] = {
    {"05f77ae18082de58b31fb645f52ec5689dce22820add8bb81439e06f01998e5f",
     "andrevp/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic@da2b870f01da36c6601557bc386d0d45c51b36fc "
     "abliteration.safetensors",
     3, 5},
    // Test only: the same file with every b set to zero.
    // The ablated path must then reproduce stock dumps bit for bit.
    {"3d126e01a7d905d49a075af976ced80a632a840a8a7dc8b14315c2dfcd345f93",
     "identity test sidecar (b = 0)", 3, 5},
    // The andrevp tensors unchanged; only the metadata names the 4.05 pack.
    {"1bb0d4132a5798d2a7da7820b65af1e5d37e39a0cf5726f1986be924f2678baa",
     "andrevp/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic@da2b870f01da36c6601557bc386d0d45c51b36fc "
     "abliteration.safetensors, 4.05 metadata copy (pack 4.05bpw_h6_ng6)",
     4, 6},
    // Qwen4-35B-A3B (format crucible.ablate.2): the davetha Heretic delta mapped to 27 sites of layers 20-30
    // (tools/qwen4_heretic_sidecar.py convert; base Qwen/Qwen4-35B-A3B@849378c8). Expert K and head K 0: native
    // FP8/BF16, which skips the check, and an EXL3 pack refuses it. The identity copies have every b zero.
    {"4c207abd5aa20955bc7f445ccc429b300aae866bf34e4f8df343eff64d61a4b4",
     "davetha/Qwen4-35B-A3B-Heretic@5c6958c207730184257aca3057904f19d7d46762 delta, pack fp8", 0, 0},
    {"731a9ef5ce5b0803231f865b3403714ba9c8a0e1c971b715708b7ccef2578155",
     "identity test sidecar (b = 0) of the davetha Qwen4 delta, pack fp8", 0, 0},
    {"8b7a5197a71578ff6ea248a4dbf03f534a64ed2234a44d687d4226f720c540af",
     "davetha/Qwen4-35B-A3B-Heretic@5c6958c207730184257aca3057904f19d7d46762 delta, pack exl3-4.08bpw-hq", 4, 6},
    {"bf0fa4fb4842767f3a08b0ca79a7e9061ae831c8b5bdf0b9783734fa51796244",
     "identity test sidecar (b = 0) of the davetha Qwen4 delta, pack exl3-4.08bpw-hq", 4, 6},
    {"2e7d929b771ce4b966c1d9f72cdd8462cef0a0bf13ff38f5b28fcfc638b90ece",
     "davetha/Qwen4-35B-A3B-Heretic@5c6958c207730184257aca3057904f19d7d46762 delta, pack exl3-5.05bpw", 5, 8},
    {"a8ea429a9727e5cd82a958e625316d91ac8a5ecf61c0c3bed1a4755480d88c6e",
     "identity test sidecar (b = 0) of the davetha Qwen4 delta, pack exl3-5.05bpw", 5, 8},
};

// Measurement only, never in the release allow list: partial ablations that a release must not load. The engine
// accepts them only in a build with -DABLATE_TEST_PINS (kAblationTestPinsBuild, FindAblationPin allow_test).
inline constexpr AblationPin kAblationTestPins[] = {
    // The 11 abl_routed sites alone, for the KL reference (the attention and shared-expert edits merged into the BF16
    // tensors of the FP8 checkpoint).
    {"f49fa03bd10355729615acbf22417eb43365aa13e896b0638dc1d0bf7e823dbd",
     "routed-only test sidecar of the davetha Qwen4 delta, pack fp8", 0, 0},
};

// The length of a per rank row: the attention input site reads the projection input, every other site reads y.
constexpr int AblationReadWidth(AblationKind kind) { return kind == AblationKind::kAttnIn ? kMixerOutWidth : kHidden; }

// Test pins load only in a build with -DABLATE_TEST_PINS (make qwen4-engine CPPFLAGS=-DABLATE_TEST_PINS): a release
// binary never accepts them, and no runtime switch exists (the switch ratchet).
#ifdef ABLATE_TEST_PINS
inline constexpr bool kAblationTestPinsBuild = true;
#else
inline constexpr bool kAblationTestPinsBuild = false;
#endif

// allow_test: also accept kAblationTestPins (kAblationTestPinsBuild, measurements only).
inline const AblationPin* FindAblationPin(const std::string& sha256, bool allow_test = false) {
  for (const AblationPin& pin : kAblationPins)
    if (sha256 == pin.sha256) return &pin;
  if (allow_test)
    for (const AblationPin& pin : kAblationTestPins)
      if (sha256 == pin.sha256) return &pin;
  return nullptr;
}

inline void CheckAblationCheckpoint(const AblationPin& pin, int expert_k, int head_k) {
  if (expert_k != pin.expert_k || head_k != pin.head_k)
    throw std::invalid_argument(
        "the ablation file was tuned on a checkpoint with expert K " + std::to_string(pin.expert_k) +
        " and head K " + std::to_string(pin.head_k) + ", but this checkpoint has expert K " +
        std::to_string(expert_k) + " and head K " + std::to_string(head_k));
}

inline AblationGeometry EngineAblationGeometry() noexcept {
  return AblationGeometry{kLayers, kHidden, kMixerOutWidth, true, nullptr};
}

// Validates the whole file against the compiled Flash-Next / Qwen4 geometry; throws std::invalid_argument.
inline AblationSet ParseAblation(const std::vector<uint8_t>& bytes) {
  return ParseAblationForGeometry(bytes, EngineAblationGeometry());
}

// The extended write (abl_attn_in, abl_routed, abl_shexp; ablation_ext_device.h) exists in every Qwen4 build: the
// single-TU Makefile build and the modular CMake build (the release binary; kernels in layers/ablation_ext_tu.hip).
#if defined(QWEN4_MODEL_TARGET)
inline constexpr bool kAblationExtWriteBuild = true;
#else
inline constexpr bool kAblationExtWriteBuild = false;
#endif

// Throws std::invalid_argument when a build without the extended write gets a file with extended sites.
inline void CheckAblationWriteSupport(const AblationSet& set, bool ext_build = kAblationExtWriteBuild) {
  if (!ext_build && AblationNeedsExtendedWrite(set))
    throw std::invalid_argument("the file has abl_attn_in, abl_routed or abl_shexp sites (format crucible.ablate.2), "
                                "and only the Qwen4 engine applies them");
}

// Reads, pins and parses CRUCIBLE_ABLATE strictly against kAblationPins. Throws std::invalid_argument.
inline AblationSet LoadAblationFile(const std::string& path, bool allow_test = false) {
  const std::vector<uint8_t> bytes = ReadAblationFileBytes(path);
  const std::string sha = Sha256Hex(bytes.data(), bytes.size());
  const AblationPin* pin = FindAblationPin(sha, allow_test);
  if (!pin)
    throw std::invalid_argument("ablation file " + path + " has sha256 " + sha +
                                ", which is not a reviewed sidecar (see kAblationPins in engine/layers/ablation.h)");
  AblationSet set = ParseAblation(bytes);
  set.sha256 = sha;
  set.pin = pin;
  return set;
}

// Engine loader: accepts pinned sidecars (kAblationPins / test pins), validated zero-expert-touch
// Rank-2 / crucible.ablate.3 sidecars, or any validated sidecar when allow_unpinned is set.
inline AblationSet LoadEngineAblationFile(const std::string& path, bool allow_test = false,
                                          bool allow_unpinned = false) {
  const std::vector<uint8_t> bytes = ReadAblationFileBytes(path);
  const std::string sha = Sha256Hex(bytes.data(), bytes.size());
  const AblationPin* pin = FindAblationPin(sha, allow_test);
  AblationSet set = ParseAblation(bytes);
  set.sha256 = sha;
  set.pin = pin;
  if (!pin && !allow_unpinned) {
    const bool zero_expert_rank2_or_v3 =
        AblationIsZeroExpertTouch(set) && (set.format == "crucible.ablate.3" || set.MaxRank() == 2);
    if (!zero_expert_rank2_or_v3) {
      throw std::invalid_argument("ablation file " + path + " has sha256 " + sha +
                                  ", which is not a reviewed sidecar (see kAblationPins in engine/layers/ablation.h)");
    }
  }
  return set;
}

// CPU reference of AblateWriteKernel's arithmetic, bit for bit: thread t of
// 256 accumulates elements t, t + 256, ... with fma, then a halving tree.
constexpr int kAblatePer = kHidden / kAblateThreads;
static_assert(kHidden % kAblateThreads == 0 && kMixerOutWidth % kAblateThreads == 0);

template <int N>
inline float AblationDotRefN(const float* y, const float* a) {
  float part[kAblateThreads];
  for (int t = 0; t < kAblateThreads; ++t) {
    float acc = 0.f;
    for (int k = 0; k < N / kAblateThreads; ++k)
      acc = std::fmaf(y[t + kAblateThreads * k], a[t + kAblateThreads * k], acc);
    part[t] = acc;
  }
  for (int s = kAblateThreads / 2; s > 0; s >>= 1)
    for (int t = 0; t < s; ++t) part[t] = part[t] + part[t + s];
  return part[0];
}

inline float AblationDotRef(const float* y, const float* a) { return AblationDotRefN<kHidden>(y, a); }

// A stock row of a mixed step (CRUCIBLE_ABLATE_MODE=request): H[s] += post[s] * y, the stock residual epilogue.
inline void AblateWriteStockRef(const float* y, const float* post, float* H) {
  for (int d = 0; d < kHidden; ++d)
    for (int s = 0; s < kStreams; ++s) H[s * kHidden + d] = std::fmaf(post[s], y[d], H[s * kHidden + d]);
}

inline void AblateWriteRef(const float* y, const float* a, const float* b, const float* post, float* H) {
  const float c = AblationDotRef(y, a);
  for (int d = 0; d < kHidden; ++d) {
    const float v = std::fmaf(-c, b[d], y[d]);
    for (int s = 0; s < kStreams; ++s) H[s * kHidden + d] = std::fmaf(post[s], v, H[s * kHidden + d]);
  }
}

// Rank-1 or Rank-2 HC write-back reference matching AblateWriteKernel (rank 1) and AblateWriteRank2Kernel (rank 2).
// a, b are row-major [rank, kHidden]. Both rank-2 dots read original y.
inline void AblateWriteRankRef(const float* y, const float* a, const float* b, int rank, const float* post, float* H) {
  if (rank == 1) {
    AblateWriteRef(y, a, b, post, H);
    return;
  }
  const float c0 = AblationDotRef(y, a);
  const float c1 = AblationDotRef(y, a + kHidden);
  const float* b0 = b;
  const float* b1 = b + kHidden;
  for (int d = 0; d < kHidden; ++d) {
    const float v0 = std::fmaf(-c0, b0[d], y[d]);
    const float v = std::fmaf(-c1, b1[d], v0);
    for (int s = 0; s < kStreams; ++s) H[s * kHidden + d] = std::fmaf(post[s], v, H[s * kHidden + d]);
  }
}

// abl_attn_in: x is the vector that the output projection reads [kMixerOutWidth], as F16 widened exactly. On FP8 it
// is the projection input; on EXL3 it is the Hadamard-rotated xh, and the engine loads a rotated to match
// (Engine::RotateAttnInRead). y' = y - b * dot(x, a); every product with b = 0 leaves y bit for bit (the stock write).
inline void AblateAttnInWriteRef(const float* y, const float* x, const float* a, const float* b, const float* post,
                                 float* H) {
  const float c = AblationDotRefN<kMixerOutWidth>(x, a);
  for (int d = 0; d < kHidden; ++d) {
    const float v = std::fmaf(-c, b[d], y[d]);
    for (int s = 0; s < kStreams; ++s) H[s * kHidden + d] = std::fmaf(post[s], v, H[s * kHidden + d]);
  }
}

// Rank-1 or Rank-2 abl_attn_in reference; a is [rank, kMixerOutWidth], b is [rank, kHidden].
inline void AblateAttnInWriteRankRef(const float* y, const float* x, const float* a, const float* b, int rank,
                                     const float* post, float* H) {
  if (rank == 1) {
    AblateAttnInWriteRef(y, x, a, b, post, H);
    return;
  }
  const float c0 = AblationDotRefN<kMixerOutWidth>(x, a);
  const float c1 = AblationDotRefN<kMixerOutWidth>(x, a + kMixerOutWidth);
  const float* b0 = b;
  const float* b1 = b + kHidden;
  for (int d = 0; d < kHidden; ++d) {
    const float v0 = std::fmaf(-c0, b0[d], y[d]);
    const float v = std::fmaf(-c1, b1[d], v0);
    for (int s = 0; s < kStreams; ++s) H[s * kHidden + d] = std::fmaf(post[s], v, H[s * kHidden + d]);
  }
}

// abl_routed (+ abl_shexp): y is the combined MoE output, y_s the shared expert output before its gate g.
// The routed pair acts on y - g * y_s, the shared pair on y_s:
//   y' = y - b_r dot(y, a_r) + g dot(y_s, a_r) b_r - g dot(y_s, a_s) b_s.
// a_s and b_s are null when the layer has no abl_shexp site. With every b zero the write is the stock write.
inline void AblateMoeWriteRef(const float* y, const float* y_s, float g, const float* a_r, const float* b_r,
                              const float* a_s, const float* b_s, const float* post, float* H) {
  const float c = AblationDotRef(y, a_r);
  const float gr = g * AblationDotRef(y_s, a_r);
  const float gs = a_s ? g * AblationDotRef(y_s, a_s) : 0.f;
  for (int d = 0; d < kHidden; ++d) {
    float v = std::fmaf(-c, b_r[d], y[d]);
    v = std::fmaf(gr, b_r[d], v);
    if (a_s) v = std::fmaf(-gs, b_s[d], v);
    for (int s = 0; s < kStreams; ++s) H[s * kHidden + d] = std::fmaf(post[s], v, H[s * kHidden + d]);
  }
}

// Rank-1/Rank-2 abl_routed (+ abl_shexp) reference matching AblateWriteMoeRank2Kernel bit for bit.
// a_r, b_r are row-major [routed_rank, kHidden] (may be null if routed_rank == 0);
// a_s, b_s are row-major [shexp_rank, kHidden] (may be null if shexp_rank == 0).
inline void AblateMoeWriteRankRef(const float* y, const float* y_s, float g, const float* a_r, const float* b_r,
                                  int routed_rank, const float* a_s, const float* b_s, int shexp_rank,
                                  const float* post, float* H) {
  const float c_r0 = routed_rank >= 1 ? AblationDotRef(y, a_r) : 0.f;
  const float gr0 = routed_rank >= 1 ? g * AblationDotRef(y_s, a_r) : 0.f;
  const float c_r1 = routed_rank >= 2 ? AblationDotRef(y, a_r + kHidden) : 0.f;
  const float gr1 = routed_rank >= 2 ? g * AblationDotRef(y_s, a_r + kHidden) : 0.f;
  const float gs0 = shexp_rank >= 1 ? g * AblationDotRef(y_s, a_s) : 0.f;
  const float gs1 = shexp_rank >= 2 ? g * AblationDotRef(y_s, a_s + kHidden) : 0.f;
  for (int d = 0; d < kHidden; ++d) {
    float v = y[d];
    if (routed_rank >= 1) {
      v = std::fmaf(-c_r0, b_r[d], v);
      v = std::fmaf(gr0, b_r[d], v);
    }
    if (routed_rank >= 2) {
      v = std::fmaf(-c_r1, b_r[kHidden + d], v);
      v = std::fmaf(gr1, b_r[kHidden + d], v);
    }
    if (shexp_rank >= 1) v = std::fmaf(-gs0, b_s[d], v);
    if (shexp_rank >= 2) v = std::fmaf(-gs1, b_s[kHidden + d], v);
    for (int s = 0; s < kStreams; ++s) H[s * kHidden + d] = std::fmaf(post[s], v, H[s * kHidden + d]);
  }
}

}  // namespace crucible
