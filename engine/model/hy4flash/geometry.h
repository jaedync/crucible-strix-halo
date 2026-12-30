// Hy4.1 Flash checkpoint geometry. Keep this leaf usable from host and HIP code.
#pragma once

#include <array>
#include <cstdint>

namespace crucible::hy4flash {

inline constexpr int kHidden = 3072, kLayers = 42;
inline constexpr int kMaxContext = 1 << 20;
inline constexpr int kVocab = 120832, kPad = 120002, kImage = 120120, kMask = 120009;
inline constexpr int kSparseLayers = 12, kSwaLayers = kLayers - kSparseLayers, kSwaWindow = 512;
inline constexpr int kHeadsSparse = 32, kHeadsSwa = 64, kKvLora = 512, kQLora = 1024;
inline constexpr int kNope = 192, kRope = 64, kVHead = 256, kQkHead = kNope + kRope;
inline constexpr int kHcMult = 4, kExperts = 512, kTopK = 16;
inline constexpr int kLatentMoe = 1536, kMoeInter = 1536, kDenseInter = 13824;
inline constexpr float kRouteScale = 3.998f, kSwiGluLimit = 10.f;
inline constexpr int kIdxHeads = 16, kIdxDim = 128, kIdxTopK = 511, kIdxGroup = 4;
inline constexpr int kIdxTokens = (kIdxTopK + 1) * kIdxGroup;
inline constexpr int kEngramHeads = 16, kEngramHeadDim = 96, kEngramDim = kEngramHeads * kEngramHeadDim;
inline constexpr int kDflyLayers = 5, kDflyMaxDraft = 7, kDflyLcRank = 128, kDflyInter = 9216;
inline constexpr int kVerifyRows = 1 + kDflyMaxDraft;
inline constexpr int kVitLayers = 27, kVitDim = 1152, kVitHeads = 16, kVitHeadDim = kVitDim / kVitHeads;
inline constexpr int kVitInter = 4304, kVitInterPad = 4352, kVitPatch = 16, kVitGrid = 128;
inline constexpr int kMaxBatchSlots = 16, kMaxBatchRows = kMaxBatchSlots * kVerifyRows;
inline constexpr int kHy4FlashMaxBatchSlots = kMaxBatchSlots, kHy4FlashMaxBatchRows = kMaxBatchRows;
inline constexpr int kMaxPrefillRows = 4096, kVisionTileRows = 256;
inline constexpr int kMinExl3K = 3, kMaxExl3K = 8;
inline constexpr bool IsHy4Exl3K(int k) noexcept {
  return (k >= kMinExl3K && k <= kMaxExl3K) || k == 35;
}

inline constexpr std::array<int, kSparseLayers> kSparseLayerIds{0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41};
inline constexpr std::array<int, 4> kEngramLayers{1, 11, 21, 31};
inline constexpr int kEngramLayerCount = int(kEngramLayers.size());
inline constexpr std::array<int, kDflyLayers> kDraftSources{25, 29, 33, 37, 41};

constexpr uint64_t LayerMask(const auto& ids) {
  uint64_t mask = 0;
  for (int id : ids) mask |= uint64_t{1} << id;
  return mask;
}
inline constexpr uint64_t kSparseMask = LayerMask(kSparseLayerIds);
inline constexpr uint64_t kSwaMask = ((uint64_t{1} << kLayers) - 1) ^ kSparseMask;
inline constexpr uint64_t kEngramMask = LayerMask(kEngramLayers);
static_assert((LayerMask(kDraftSources) & ~kSparseMask) == 0);

// Non-members have no storage in that bank. Indices increase in checkpoint order.
constexpr auto LayerMap(uint64_t mask) {
  std::array<int, kLayers> slots{};
  int slot = 0;
  for (int i = 0; i < kLayers; ++i) slots[i] = (mask >> i) & 1 ? slot++ : -1;
  return slots;
}
inline constexpr auto kSparseSource = LayerMap(kSparseMask);
inline constexpr auto kSwaRing = LayerMap(kSwaMask);
inline constexpr auto kEngramSlot = LayerMap(kEngramMask);
constexpr bool Sparse(int layer) { return layer >= 0 && layer < kLayers && ((kSparseMask >> layer) & 1); }

// Phase 1 oracle names.
inline constexpr int kLatent = kLatentMoe;
inline constexpr int kTop = kTopK, kGroup = kIdxGroup, kGroups = kIdxTopK + 1;
inline constexpr int kWindow = kSwaWindow, kStreams = kHcMult, kChannels = kEngramHeadDim;
inline constexpr int kRank = kDflyLcRank, kSlots = kDflyMaxDraft;

}  // namespace crucible::hy4flash
