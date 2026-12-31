// Value types, geometry constants, and prefix-hash helpers for the unified dynamic paged KV pool.
#pragma once

#include "kv_spill_budget.h"
#include "sha256.h"
#include "tenant.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP__)
#define KV_POOL_HD __host__ __device__
#else
#define KV_POOL_HD
#endif

namespace crucible {

enum class PrefixUse { Prompt, Replay };

// The scheduler sends the original penalty boundary on resumes and continuations, even
// with neutral penalties. Equality means prefill paused before the first output token.
inline PrefixUse ClassifyPrefix(int penalty_prompt, size_t tokens) {
  return penalty_prompt >= 0 && size_t(penalty_prompt) <= tokens ? PrefixUse::Replay : PrefixUse::Prompt;
}

inline constexpr uint32_t kKvPageTokens = 64;
inline constexpr uint32_t kKvPageShift = 6;
inline constexpr uint32_t kKvPageMask = kKvPageTokens - 1;
inline constexpr uint32_t kKvMaxSegments = 256;
inline constexpr uint32_t kKvDefaultPagesPerSegment = 1024;
inline constexpr uint32_t kKvSegmentShift = 10;
inline constexpr uint32_t kKvSegmentMask = kKvDefaultPagesPerSegment - 1;
inline constexpr int32_t kInvalidPageId = -1;
inline constexpr uint32_t kInvalidTreeNode = std::numeric_limits<uint32_t>::max();

// Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) exact KV, index, and GDP recurrent bank geometry.
inline constexpr uint64_t kNemoTargetDsaLayers = 8;
inline constexpr uint64_t kNemoTargetDsaKvRowBytes = 528;     // 256 B K FP8 + 256 B V FP8 + 16 B scales
inline constexpr uint64_t kNemoIndexKeyBytes = 132;           // 128 B FP8 index key + 4 B FP32 scale
inline constexpr uint64_t kNemoMtpDraftKvRowBytes = 1024;     // 2 * 256 BF16 K/V
inline constexpr uint64_t kNemoKvIndexBytesPerToken =
    kNemoTargetDsaLayers * (kNemoTargetDsaKvRowBytes + kNemoIndexKeyBytes) +
    (kNemoMtpDraftKvRowBytes + kNemoIndexKeyBytes);           // 6,436 B
inline constexpr uint64_t kNemoScoreSlotBytesPerToken = 4;    // Reusable DSA score buffer allowance
inline constexpr uint64_t kNemoBudgetBytesPerToken =
    kNemoKvIndexBytesPerToken + kNemoScoreSlotBytesPerToken;  // 6,440 B
inline constexpr uint64_t kNemoPagePayloadBytes = kKvPageTokens * kNemoKvIndexBytesPerToken;  // 411,904 B
inline constexpr uint64_t kNemoPageBudgetBytes = kKvPageTokens * kNemoBudgetBytesPerToken;    // 412,160 B
inline constexpr uint64_t kNemoSegmentPayloadBytes =
    uint64_t(kKvDefaultPagesPerSegment) * kNemoPagePayloadBytes;                              // 421,789,696 B
inline constexpr uint64_t kNemoGdpBankBytes = 31653888ULL;    // 32 GDP layers * 989,184 B
inline constexpr uint64_t kNemoAnchorBytes = 3072ULL * 4ULL;  // Final FP32 hidden row
inline constexpr uint64_t kNemoGdpCheckpointBytes = kNemoGdpBankBytes + kNemoAnchorBytes;     // 31,666,176 B

static_assert(kNemoKvIndexBytesPerToken == 6436);
static_assert(kNemoBudgetBytesPerToken == 6440);
static_assert(kNemoPagePayloadBytes == 411904);
static_assert(kNemoPageBudgetBytes == 412160);
static_assert(kNemoSegmentPayloadBytes == 421789696ULL);

// Qwen4 (qwen4_moe / qwen4_exp / qwen4_dense) exact unified paged KV geometry.
// QSA KV default STAYS FP16 (2,048 B/pos per QSA layer: 2 heads * 256 dim * 2 B * K/V).
// Power-of-2 segment geometry (256 pages/seg, shift=8, mask=255) eliminates udiv in HIP kernels.
#ifndef QSA_SEG_CONSTANTS_DEFINED
#define QSA_SEG_CONSTANTS_DEFINED
inline constexpr uint32_t kQsaSegShift = 8;
inline constexpr uint32_t kQsaPagesPerSegment = 1u << kQsaSegShift;  // 256
inline constexpr uint32_t kQsaSegMask = kQsaPagesPerSegment - 1;     // 255
inline constexpr uint32_t kQsaMaxSegments = kKvMaxSegments;          // 256
inline constexpr uint32_t kQsaOverflowSegId = kQsaMaxSegments;       // 256
inline constexpr uint32_t kQsaSegTableSlots = kQsaMaxSegments + 1;   // 257
#endif

inline constexpr uint64_t kQwen4MoeTrunkQsaLayers = 10;    // 40-layer Qwen4-35B-A3B
inline constexpr uint64_t kQwen4ExpTrunkQsaLayers = 12;    // 48-layer Qwen3.8-Flash-Next
inline constexpr uint64_t kQwen4DenseTrunkQsaLayers = 10;  // 40-layer Qwen4-27B dense
inline constexpr uint64_t kQwen4Fp16KvBytesPerPos = 2048;  // 2 * 256 * 2 (K) + 2 * 256 * 2 (V)
inline constexpr uint64_t kQwen4PoolBlocksPerPage = kKvPageTokens / 4;  // 16 four-token blocks per 64-token page

inline constexpr uint64_t kQwen4MoeFp16Bf16PageBytes =
    kQwen4MoeTrunkQsaLayers * (kKvPageTokens * kQwen4Fp16KvBytesPerPos + kQwen4PoolBlocksPerPage * 128ULL * 2ULL);
inline constexpr uint64_t kQwen4MoeFp16Fp32PageBytes =
    kQwen4MoeTrunkQsaLayers * (kKvPageTokens * kQwen4Fp16KvBytesPerPos + kQwen4PoolBlocksPerPage * 128ULL * 4ULL);
inline constexpr uint64_t kQwen4ExpFp16Bf16PageBytes =
    kQwen4ExpTrunkQsaLayers * (kKvPageTokens * kQwen4Fp16KvBytesPerPos + kQwen4PoolBlocksPerPage * 128ULL * 2ULL);
inline constexpr uint64_t kQwen4ExpFp16Fp32PageBytes =
    kQwen4ExpTrunkQsaLayers * (kKvPageTokens * kQwen4Fp16KvBytesPerPos + kQwen4PoolBlocksPerPage * 128ULL * 4ULL);
inline constexpr uint64_t kQwen4DenseFp16Bf16PageBytes =
    kQwen4DenseTrunkQsaLayers * (kKvPageTokens * kQwen4Fp16KvBytesPerPos + kQwen4PoolBlocksPerPage * 256ULL * 2ULL);
inline constexpr uint64_t kQwen4DenseFp16Fp32PageBytes =
    kQwen4DenseTrunkQsaLayers * (kKvPageTokens * kQwen4Fp16KvBytesPerPos + kQwen4PoolBlocksPerPage * 256ULL * 4ULL);

static_assert(kQwen4MoeFp16Bf16PageBytes == 1351680ULL);
static_assert(kQwen4MoeFp16Fp32PageBytes == 1392640ULL);
static_assert(kQwen4ExpFp16Bf16PageBytes == 1622016ULL);
static_assert(kQwen4ExpFp16Fp32PageBytes == 1671168ULL);
static_assert(kQwen4DenseFp16Bf16PageBytes == 1392640ULL);
static_assert(kQwen4DenseFp16Fp32PageBytes == 1474560ULL);

// Parses "<prefix>avg10=<float> ..." from Linux /proc/pressure/memory (gracefully returns nullopt if absent/malformed).
inline std::optional<double> ParsePsiAvg10(std::string_view text, std::string_view prefix) {
  std::istringstream iss{std::string(text)};
  for (std::string line; std::getline(iss, line);) {
    if (!line.starts_with(prefix)) continue;
    const size_t pos = line.find("avg10=");
    if (pos == std::string::npos) return std::nullopt;
    const char* start = line.c_str() + pos + 6;
    char* end = nullptr;
    const double val = std::strtod(start, &end);
    if (end == start || (*end != '\0' && !std::isspace(static_cast<unsigned char>(*end))) ||
        !std::isfinite(val) || val < 0.0) {
      return std::nullopt;
    }
    return val;
  }
  return std::nullopt;
}

inline std::optional<double> ParsePsiSomeAvg10(std::string_view text) { return ParsePsiAvg10(text, "some "); }
inline std::optional<double> ParsePsiFullAvg10(std::string_view text) { return ParsePsiAvg10(text, "full "); }

using BlockDigest = std::array<uint8_t, 32>;

struct ImageSpanDesc {
  int32_t offset = 0;
  int32_t end = 0;
  int32_t height = 0;
  int32_t width = 0;
  BlockDigest digest{};

  bool operator==(const ImageSpanDesc&) const = default;
};

struct PageKey {
  StateTenant tenant{};
  BlockDigest prefix_block_hash{};
  BlockDigest image_digest{};

  bool operator==(const PageKey&) const = default;
};

struct PageKeyHash {
  size_t operator()(const PageKey& key) const noexcept {
    auto load64 = [](const uint8_t* p) noexcept -> uint64_t {
      uint64_t v = 0;
      std::memcpy(&v, p, sizeof(v));
      return v;
    };
    uint64_t h = load64(key.prefix_block_hash.data()) ^ (load64(key.prefix_block_hash.data() + 8) * 0x9e3779b97f4a7c15ULL);
    h ^= load64(key.tenant.data()) * 0xbf58476d1ce4e5b9ULL;
    h ^= load64(key.image_digest.data()) * 0x94d049bb133111ebULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return static_cast<size_t>(h);
  }
};

inline void HashLittleEndian32(Sha256& sha, uint32_t value) {
  const uint8_t bytes[4] = {
      static_cast<uint8_t>(value & 0xffu),
      static_cast<uint8_t>((value >> 8) & 0xffu),
      static_cast<uint8_t>((value >> 16) & 0xffu),
      static_cast<uint8_t>((value >> 24) & 0xffu),
  };
  sha.Update(bytes, sizeof(bytes));
}

inline uint64_t KvSaturatingAdd(uint64_t a, uint64_t b) noexcept {
  return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

// Computes the content digest over every valid image span overlapping [block_start, block_start + block_len).
// Ignores empty or inverted spans (end <= offset) and returns all-zero digest for text-only blocks.
inline BlockDigest ComputeBlockImageDigest(std::span<const ImageSpanDesc> images, size_t block_start,
                                           size_t block_len) {
  if (images.empty() || block_len == 0) return {};
  const int64_t start = static_cast<int64_t>(block_start);
  const int64_t end = start + static_cast<int64_t>(block_len);
  bool any = false;
  static constexpr char kTag[] = "crucible-kv-block-img-v1";
  Sha256 sha;
  for (const auto& img : images) {
    if (img.end <= img.offset || img.end <= start || img.offset >= end) continue;
    if (!any) {
      sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
      any = true;
    }
    HashLittleEndian32(sha, static_cast<uint32_t>(img.offset));
    HashLittleEndian32(sha, static_cast<uint32_t>(img.end));
    HashLittleEndian32(sha, static_cast<uint32_t>(img.height));
    HashLittleEndian32(sha, static_cast<uint32_t>(img.width));
    sha.Update(img.digest.data(), img.digest.size());
  }
  return any ? sha.Digest() : BlockDigest{};
}

// Computes a chained cryptographic block hash scoped to tenant, parent chain, tokens, and image digest.
inline BlockDigest ComputePrefixBlockHash(const StateTenant& tenant, const BlockDigest& parent_hash,
                                          std::span<const int32_t> tokens, const BlockDigest& image_digest) {
  static constexpr char kTag[] = "crucible-kv-page-v1";
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
  sha.Update(tenant.data(), tenant.size());
  sha.Update(parent_hash.data(), parent_hash.size());
  HashLittleEndian32(sha, static_cast<uint32_t>(tokens.size()));
  if constexpr (std::endian::native == std::endian::little) {
    // The tokens already have the hashed byte order, so whole SHA blocks go in without a copy of each token.
    sha.Update(reinterpret_cast<const uint8_t*>(tokens.data()), tokens.size_bytes());
  } else {
    for (int32_t tok : tokens) HashLittleEndian32(sha, static_cast<uint32_t>(tok));
  }
  sha.Update(image_digest.data(), image_digest.size());
  return sha.Digest();
}

// A sequence can leave its base tenant at a block, and change tenant again later. Blocks from first_block on
// use `tenant`, up to the next span. Hashes still chain from the base pages, so all tenants share those pages,
// and a lookup under the base tenant cannot name a later page. Spans are in block order.
struct TenantSpan {
  size_t first_block = 0;
  StateTenant tenant{};

  bool operator==(const TenantSpan&) const = default;
};
using TenantChain = std::vector<TenantSpan>;

inline const StateTenant& BlockTenant(const StateTenant& base, std::span<const TenantSpan> chain, size_t block) noexcept {
  for (size_t i = chain.size(); i-- > 0;) {
    if (block >= chain[i].first_block) return chain[i].tenant;
  }
  return base;
}

// Device-compatible read-only view mapping logical token position `pos` to `(page_ids[pos >> 6], pos & 63)`.
// Phase 2B wires this directly into NemoChonk's DSA and MTP attention kernels.
struct PageTableView {
  const int32_t* page_ids = nullptr;
  int32_t num_pages = 0;
  int32_t token_count = 0;
  uint64_t mapping_generation = 0;  // Zero denotes an unbound table.

  KV_POOL_HD constexpr int32_t LogicalPage(int32_t pos) const noexcept { return pos >> kKvPageShift; }
  KV_POOL_HD constexpr int32_t SlotInPage(int32_t pos) const noexcept { return pos & static_cast<int32_t>(kKvPageMask); }
  KV_POOL_HD constexpr int32_t PhysicalPage(int32_t pos) const noexcept {
    if (pos < 0 || pos >= token_count || !page_ids) return kInvalidPageId;
    const int32_t logical = pos >> kKvPageShift;
    return (logical >= 0 && logical < num_pages) ? page_ids[logical] : kInvalidPageId;
  }
};

struct GdpCheckpointMeta {
  uint64_t checkpoint_id = 0;
  uint32_t token_pos = 0;
  uint64_t bytes = kNemoGdpCheckpointBytes;

  bool operator==(const GdpCheckpointMeta&) const = default;
};

enum class PageState : uint8_t {
  Free = 0,
  Active = 1,
  ColdCached = 2,
  Spilling = 3,
};

struct PoolCounts {
  uint32_t total_pages = 0;
  uint32_t free_pages = 0;
  uint32_t active_unique_pages = 0;
  uint32_t cold_cached_pages = 0;
  uint32_t spilling_pages = 0;

  bool Conserved() const noexcept {
    return uint64_t(free_pages) + uint64_t(active_unique_pages) + uint64_t(cold_cached_pages) +
               uint64_t(spilling_pages) ==
           uint64_t(total_pages);
  }
};

enum class SegmentState : uint8_t {
  Unallocated = 0,
  Active = 1,
  Retiring = 2,
};

struct SegmentSnapshot {
  uint32_t id = 0;
  SegmentState state = SegmentState::Unallocated;
  uint32_t pages_total = 0;
  uint32_t pages_active = 0;
  uint32_t pages_shared = 0;
  uint32_t pages_cold = 0;
  uint32_t pages_spilling = 0;
  uint32_t pages_free = 0;
};

struct PageRelocationDesc {
  int32_t src_page_id = kInvalidPageId;
  int32_t dst_page_id = kInvalidPageId;
  uint32_t rows = kKvPageTokens;

  bool operator==(const PageRelocationDesc&) const = default;
};

enum class ShrinkReason { Manual, Idle, Pressure };

struct ShrinkResult {
  uint32_t cold_pages_evicted = 0;
  bool started = false;
  bool ready_to_finalize = false;
  uint32_t segment_id = 0;
  std::vector<PageRelocationDesc> relocations;
  std::vector<uint64_t> remapped_seq_ids;
};

struct SequencePageBreakdown {
  uint32_t private_pages = 0;
  uint32_t shared_prefix_pages = 0;
};

struct PoolStats {
  uint64_t prefix_page_hits = 0;
  uint64_t prefix_page_misses = 0;
  uint64_t deduplicated_pages = 0;
  uint64_t cow_copies = 0;
  uint64_t cold_evictions = 0;
  uint64_t idle_shrink_evicted_pages = 0;
  uint64_t pressure_shrink_evicted_pages = 0;
  uint64_t probation_evictions = 0;
  uint64_t protected_evictions = 0;
  uint64_t probation_promotions = 0;
  uint64_t urgent_spill_bypasses = 0;
  uint64_t spills_enqueued = 0;
  uint64_t spills_completed = 0;
  uint64_t spills_failed = 0;
  uint64_t preemptions = 0;
  uint64_t gdp_checkpoints_attached = 0;
  uint64_t gdp_checkpoints_evicted = 0;
  uint64_t segment_expands = 0;
  uint64_t segment_shrinks = 0;
  uint64_t page_relocations = 0;
};

struct PoolClock {
  double now_s = 0.0;
  uint64_t day_id = 0;
  double nvme_temp_c = 45.0;
};

struct KvPagePoolConfig {
  uint32_t total_pages = 0;
  uint64_t page_bytes = kNemoPageBudgetBytes;
  uint32_t max_active_sequences = 0;  // 0 means bounded only by pool pages
  // Dynamic chunked segment geometry (pages_per_segment == 0 => legacy single fixed segment of total_pages).
  uint32_t pages_per_segment = 0;
  uint32_t min_segments = 1;
  uint32_t initial_segments = 0;
  uint32_t max_segments = 1;
  double cold_max_idle_seconds = 0.0;  // Idle contraction can evict cold pages this old. 0: never.
  SpillBudgetConfig spill{};
};

struct SequenceRequest {
  uint64_t request_id = 0;
  StateTenant tenant = kLocalTenant;
  std::vector<int32_t> prompt_tokens;
  std::vector<ImageSpanDesc> images;
  uint32_t max_new_tokens = 0;
  TenantChain chain;
};

struct PrefixPlan {
  std::vector<uint32_t> matched_nodes;
  std::vector<int32_t> matched_page_ids;
  std::vector<BlockDigest> matched_hashes;
  uint32_t cold_matched_pages = 0;
  uint32_t new_pages_needed = 0;
  uint32_t total_pages_needed = 0;
};

struct EvictResult {
  bool evicted = false;
  int32_t page_id = kInvalidPageId;
  bool from_probation = false;
  SpillDecision spill_decision = SpillDecision::DropQueueFull;
  bool bypassed_spill = false;
  std::optional<GdpCheckpointMeta> evicted_gdp_checkpoint;
};

enum class GrowStatus : uint8_t {
  Ok = 0,
  Preempted = 1,
  WaitForSpill = 2,
  ExceedsPoolCapacity = 3,
  UnknownSequence = 4,
};

struct CowCopyDesc {
  int32_t src_page_id = kInvalidPageId;
  int32_t dst_page_id = kInvalidPageId;
  uint32_t partial_len = 0;

  bool operator==(const CowCopyDesc&) const = default;
};

struct TailPrivateResult {
  bool ok = false;
  std::optional<CowCopyDesc> cow_copy;
};

struct EnqueuedSpillDesc {
  int32_t page_id = kInvalidPageId;
  PageKey key{};
  std::optional<GdpCheckpointMeta> gdp_checkpoint;
  bool is_protected = false;

  bool operator==(const EnqueuedSpillDesc&) const = default;
};

struct GrowResult {
  GrowStatus status = GrowStatus::Ok;
  uint32_t cow_copies = 0;
  uint32_t allocated_pages = 0;
  uint32_t deduplicated_pages = 0;
  std::optional<CowCopyDesc> cow_copy;
  std::vector<uint64_t> preempted_request_ids;
};

enum class AdmitStatus : uint8_t {
  Admitted = 0,
  Queued = 1,
  RejectedDuplicate = 2,
  RejectedEmpty = 3,
  RejectedExceedsPool = 4,
};

struct AdmitResult {
  AdmitStatus status = AdmitStatus::Queued;
  uint32_t matched_prefix_pages = 0;
  uint32_t matched_prefix_tokens = 0;
  uint32_t allocated_new_pages = 0;
  size_t queue_position = 0;
};

}  // namespace crucible

#undef KV_POOL_HD
