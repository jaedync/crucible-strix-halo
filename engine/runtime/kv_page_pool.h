// Unified dynamic paged KV pool, refcounted prefix page tree, and strict FIFO admission controller.
// CPU-testable foundation for dynamic UMA KV allocation (Phase 2A) with a GPU PageTableView for Phase 2B.
#pragma once

#include "kv_spill_budget.h"
#include "sha256.h"
#include "tenant.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <list>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP__)
#define KV_POOL_HD __host__ __device__
#else
#define KV_POOL_HD
#endif

namespace crucible {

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

// Parses "some avg10=<float> ..." from Linux /proc/pressure/memory (gracefully returns nullopt if absent/malformed).
inline std::optional<double> ParsePsiSomeAvg10(std::string_view text) {
  std::istringstream iss{std::string(text)};
  for (std::string line; std::getline(iss, line);) {
    if (!line.starts_with("some ")) continue;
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
  for (int32_t tok : tokens) {
    HashLittleEndian32(sha, static_cast<uint32_t>(tok));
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

class KvPagePool {
 public:
  struct ActiveSequenceView {
    uint64_t request_id = 0;
    uint64_t admit_order = 0;
    StateTenant tenant = kLocalTenant;
    size_t token_count = 0;
    size_t page_count = 0;
    uint32_t partial_tokens = 0;
  };

  explicit KvPagePool(KvPagePoolConfig config) : config_(config), spill_budget_(config.spill) {
    if (config_.pages_per_segment > 0) {
      if (config_.min_segments == 0 || config_.max_segments < config_.min_segments ||
          config_.max_segments > kKvMaxSegments) {
        throw std::invalid_argument("KvPagePool invalid dynamic segment bounds");
      }
      const uint32_t init_segs = config_.initial_segments > 0 ? config_.initial_segments : config_.min_segments;
      if (init_segs < config_.min_segments || init_segs > config_.max_segments) {
        throw std::invalid_argument("KvPagePool initial_segments out of [min_segments, max_segments]");
      }
      if (uint64_t(config_.max_segments) * uint64_t(config_.pages_per_segment) >
          static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("KvPagePool max segment pages exceed INT32_MAX");
      }
      pages_per_segment_ = config_.pages_per_segment;
      min_segments_ = config_.min_segments;
      max_segments_ = config_.max_segments;
      config_.total_pages = init_segs * pages_per_segment_;
      for (uint32_t s = 0; s < init_segs; ++s) {
        AppendSegmentInternal(/*count_as_expand=*/false);
      }
    } else {
      if (config_.total_pages == 0 ||
          config_.total_pages > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("KvPagePool total_pages must be in [1, INT32_MAX]");
      }
      pages_per_segment_ = config_.total_pages;
      min_segments_ = 1;
      max_segments_ = 1;
      AppendSegmentInternal(/*count_as_expand=*/false);
    }
  }

  uint32_t TotalPages() const noexcept { return counts_.total_pages; }
  uint32_t MaxTotalPages() const noexcept { return max_segments_ * pages_per_segment_; }
  uint32_t PagesPerSegment() const noexcept { return pages_per_segment_; }
  uint32_t AllocatedSegments() const noexcept { return static_cast<uint32_t>(segments_.size()); }
  uint32_t MinSegments() const noexcept { return min_segments_; }
  uint32_t MaxSegments() const noexcept { return max_segments_; }
  std::optional<uint32_t> RetiringSegmentId() const noexcept { return retiring_seg_; }
  bool HasRetiringSegment() const noexcept { return retiring_seg_.has_value(); }
  uint32_t NextExpandSegmentId() const noexcept { return static_cast<uint32_t>(segments_.size()); }
  bool CanFinalizeRetiringSegment() const noexcept {
    if (!retiring_seg_.has_value() || segments_.empty() || *retiring_seg_ != segments_.size() - 1) return false;
    const SegmentDesc& tail = segments_[*retiring_seg_];
    return tail.pages_active == 0 && tail.pages_cold == 0 && tail.pages_spilling == 0 &&
           tail.pages_free == pages_per_segment_;
  }
  uint64_t PageBytes() const noexcept { return config_.page_bytes; }
  uint32_t MaxActiveSequences() const noexcept { return config_.max_active_sequences; }
  PoolCounts Counts() const noexcept { return counts_; }
  const PoolStats& Stats() const noexcept { return stats_; }
  const SpillBudget& GetSpillBudget() const noexcept { return spill_budget_; }
  size_t ActiveSequenceCount() const noexcept { return sequences_.size(); }
  size_t ColdLeafCount() const noexcept { return probation_leaves_.size() + protected_leaves_.size(); }
  size_t ProbationLeafCount() const noexcept { return probation_leaves_.size(); }
  size_t ProtectedLeafCount() const noexcept { return protected_leaves_.size(); }
  size_t GdpCheckpointCount() const noexcept { return gdp_checkpoint_count_; }
  uint64_t GdpCheckpointBytes() const noexcept { return gdp_checkpoint_bytes_; }

  uint32_t AllocatableFreePages() const noexcept {
    if (!retiring_seg_.has_value()) return counts_.free_pages;
    const uint32_t retiring_free = segments_[*retiring_seg_].pages_free;
    return counts_.free_pages >= retiring_free ? counts_.free_pages - retiring_free : 0;
  }

  bool CanExpandSegment() const noexcept {
    return !retiring_seg_.has_value() && segments_.size() < max_segments_;
  }

  std::optional<uint32_t> ExpandSegment() {
    if (!CanExpandSegment()) return std::nullopt;
    const uint32_t seg_id = AppendSegmentInternal(/*count_as_expand=*/true);
    return seg_id;
  }

  uint32_t TailSegmentId() const noexcept { return segments_.empty() ? 0 : AllocatedSegments() - 1; }
  uint32_t TailSegmentColdPages() const noexcept { return segments_.empty() ? 0 : segments_.back().pages_cold; }

  // The timer and the retirement decision must use the same occupancy threshold (#176).
  bool WithinIdleShrinkCap() const noexcept {
    const uint32_t occupied = counts_.active_unique_pages + counts_.cold_cached_pages - expired_cold_pages_;
    return AllocatedSegments() > min_segments_ && occupied <= TailSegmentId() * pages_per_segment_ / 2;
  }

  bool CanIdleShrinkTailSegment() const noexcept {
    if (!WithinIdleShrinkCap() || retiring_seg_) return false;
    const auto& tail = segments_.back();
    if (tail.pages_cold != tail.pages_expired) return false;
    // In-flight spills can leave too few free destinations. Never evict a prefix to relocate active pages.
    return counts_.free_pages - tail.pages_free >= tail.pages_active;
  }

  // With an age limit, an idle pool releases all unused segments at once, not one per delay. Active requests would
  // wait for the whole release, so they keep the old pace.
  bool IdleShrinkReleasesAll() const noexcept { return config_.cold_max_idle_seconds > 0.0 && sequences_.empty(); }
  uint32_t ExpiredColdPages() const noexcept { return expired_cold_pages_; }

  // #297: marks the cold pages that no request used for cold_max_idle_seconds. Marked pages stay cached until idle
  // contraction or an allocation needs them. The age counts from the first call that sees the page cold, so a page
  // never expires early. The scan reads each page, so it runs at most once a second.
  void ExpireColdPages(double now_s) noexcept {
    if (config_.cold_max_idle_seconds <= 0.0 || now_s - last_expire_scan_s_ < 1.0) return;
    last_expire_scan_s_ = now_s;
    for (size_t pid = 0; pid < pages_.size(); ++pid) {
      PageDesc& page = pages_[pid];
      if (page.state != PageState::ColdCached || page.expired) continue;
      if (page.cold_since_s < 0.0) page.cold_since_s = now_s;
      if (now_s - page.cold_since_s < config_.cold_max_idle_seconds) continue;
      page.expired = true;
      ++expired_cold_pages_;
      ++SegmentForPage(static_cast<int32_t>(pid)).pages_expired;
    }
  }

  bool CanShrinkTailSegment() const noexcept {
    if (retiring_seg_.has_value()) return false;
    if (segments_.size() <= min_segments_) return false;
    const uint32_t tail_id = static_cast<uint32_t>(segments_.size()) - 1;
    const uint32_t remaining_cap = tail_id * pages_per_segment_;
    const uint32_t spilling_outside_tail = counts_.spilling_pages >= segments_[tail_id].pages_spilling
                                               ? counts_.spilling_pages - segments_[tail_id].pages_spilling
                                               : 0;
    return uint64_t(counts_.active_unique_pages) + uint64_t(spilling_outside_tail) <= uint64_t(remaining_cap);
  }

  // Begins retiring the highest active segment: freezes allocations to it, evicts cold subtrees
  // touching it (spilling cold leaves in the retiring segment if allow_spill_cold), and relocates
  // every active page in it to non-retiring segments. Caller must execute GPU copies for
  // res.relocations, rebind res.remapped_seq_ids, synchronize GPU, and then call FinalizeShrinkTailSegment.
  ShrinkResult BeginShrinkTailSegment(PoolClock clock, bool allow_spill_cold,
                                      ShrinkReason reason = ShrinkReason::Manual) {
    ShrinkResult res;
    if (!CanShrinkTailSegment() || (reason == ShrinkReason::Idle && !CanIdleShrinkTailSegment())) return res;
    const uint64_t before = stats_.cold_evictions;
    const uint32_t tail_id = TailSegmentId();
    segments_[tail_id].state = SegmentState::Retiring;
    retiring_seg_ = tail_id;
    res.started = true;
    res.segment_id = tail_id;

    const int32_t seg_begin = static_cast<int32_t>(tail_id * pages_per_segment_);
    const int32_t seg_end = seg_begin + static_cast<int32_t>(pages_per_segment_);

    // Step 1: Evict all ColdCached pages residing in the retiring segment (bottom-up subtree detach).
    for (int32_t pid = seg_begin; pid < seg_end; ++pid) {
      if (pages_[static_cast<size_t>(pid)].state != PageState::ColdCached) continue;
      const uint32_t nid = pages_[static_cast<size_t>(pid)].tree_node;
      if (nid != kInvalidTreeNode) {
        EvictColdSubtree(nid, tail_id, clock, allow_spill_cold);
      }
    }

    // Step 2: Relocate every Active page in the retiring segment into free pages in segments < tail_id.
    std::unordered_set<uint64_t> remapped_set;
    for (int32_t src_pid = seg_begin; src_pid < seg_end; ++src_pid) {
      if (pages_[static_cast<size_t>(src_pid)].state != PageState::Active) continue;
      const int32_t dst_pid = AllocateOneFreePageOutsideRetiring(clock);
      if (dst_pid == kInvalidPageId) {
        // Should never happen because CanShrinkTailSegment verified active + spilling_outside <= remaining_cap.
        break;
      }
      RelocateActivePage(src_pid, dst_pid, remapped_set);
      res.relocations.push_back(PageRelocationDesc{src_pid, dst_pid, kKvPageTokens});
    }
    res.remapped_seq_ids.assign(remapped_set.begin(), remapped_set.end());
    std::sort(res.remapped_seq_ids.begin(), res.remapped_seq_ids.end());

    const SegmentDesc& tail = segments_[tail_id];
    res.ready_to_finalize =
        (tail.pages_active == 0 && tail.pages_cold == 0 && tail.pages_spilling == 0 &&
         tail.pages_free == pages_per_segment_);
    // Count descendants in other segments and any cold victims needed for relocation.
    res.cold_pages_evicted = static_cast<uint32_t>(stats_.cold_evictions - before);
    if (res.cold_pages_evicted) RecordShrinkEvictions(res, reason, clock.now_s);
    return res;
  }

  // Completes tail segment contraction after GPU relocation sync and async spill drain.
  bool FinalizeShrinkTailSegment(uint32_t segment_id) {
    if (!retiring_seg_.has_value() || *retiring_seg_ != segment_id) return false;
    if (segments_.empty() || segment_id != segments_.size() - 1) return false;
    const SegmentDesc& tail = segments_[segment_id];
    if (tail.pages_active != 0 || tail.pages_cold != 0 || tail.pages_spilling != 0 ||
        tail.pages_free != pages_per_segment_) {
      return false;
    }
    counts_.total_pages -= pages_per_segment_;
    counts_.free_pages -= pages_per_segment_;
    pages_.resize(counts_.total_pages);
    segments_.pop_back();
    retiring_seg_.reset();
    ++stats_.segment_shrinks;
    return true;
  }

  std::vector<SegmentSnapshot> SegmentSnapshots() const {
    std::vector<SegmentSnapshot> out;
    out.reserve(segments_.size());
    for (uint32_t i = 0; i < segments_.size(); ++i) {
      const SegmentDesc& seg = segments_[i];
      uint32_t shared = 0;
      const uint32_t base = i * pages_per_segment_;
      for (uint32_t off = 0; off < pages_per_segment_; ++off) {
        const PageDesc& p = pages_[base + off];
        if (p.state == PageState::Active && p.active_ref > 1) ++shared;
      }
      out.push_back(SegmentSnapshot{
          i, seg.state, pages_per_segment_, seg.pages_active, shared, seg.pages_cold, seg.pages_spilling, seg.pages_free,
      });
    }
    return out;
  }

  uint32_t ActiveSharedPageCount() const noexcept {
    uint32_t shared = 0;
    for (const auto& p : pages_) {
      if (p.state == PageState::Active && p.active_ref > 1) ++shared;
    }
    return shared;
  }

  uint64_t DedupSavedTokens() const noexcept {
    uint64_t saved_pages = 0;
    for (const auto& p : pages_) {
      if (p.state == PageState::Active && p.active_ref > 1) {
        saved_pages += uint64_t(p.active_ref - 1);
      }
    }
    return saved_pages * uint64_t(kKvPageTokens);
  }

  // Returns (probation_pages, protected_pages) across all ColdCached pages.
  std::pair<uint32_t, uint32_t> ColdTierPageCounts() const noexcept {
    uint32_t probation = 0, prot = 0;
    for (const auto& p : pages_) {
      if (p.state != PageState::ColdCached || p.tree_node == kInvalidTreeNode) continue;
      if (nodes_[p.tree_node].proven) ++prot;
      else ++probation;
    }
    return {probation, prot};
  }

  SequencePageBreakdown GetSequencePageBreakdown(uint64_t seq_id) const noexcept {
    SequencePageBreakdown out;
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return out;
    for (int32_t pid : it->second.page_ids) {
      if (pid < 0 || static_cast<uint32_t>(pid) >= counts_.total_pages) continue;
      if (pages_[static_cast<size_t>(pid)].active_ref > 1) ++out.shared_prefix_pages;
      else ++out.private_pages;
    }
    return out;
  }

  bool HasSequence(uint64_t seq_id) const noexcept { return sequences_.contains(seq_id); }

  PageState GetPageState(int32_t page_id) const {
    if (page_id < 0 || static_cast<uint32_t>(page_id) >= counts_.total_pages) {
      throw std::out_of_range("KvPagePool page_id out of range");
    }
    return pages_[static_cast<size_t>(page_id)].state;
  }

  uint32_t GetPageActiveRef(int32_t page_id) const {
    if (page_id < 0 || static_cast<uint32_t>(page_id) >= counts_.total_pages) {
      throw std::out_of_range("KvPagePool page_id out of range");
    }
    return pages_[static_cast<size_t>(page_id)].active_ref;
  }

  std::vector<int32_t> SpillingPageIds() const {
    std::vector<int32_t> ids;
    ids.reserve(spilling_.size());
    for (const auto& [page_id, _] : spilling_) ids.push_back(page_id);
    std::sort(ids.begin(), ids.end());
    return ids;
  }

  // Drains GDP checkpoints detached by eviction or release so Phase 2B can reclaim their banks.
  std::vector<GdpCheckpointMeta> DrainEvictedGdpCheckpoints() {
    std::vector<GdpCheckpointMeta> out;
    out.swap(evicted_gdp_checkpoints_);
    return out;
  }

  // Drains newly enqueued SSD spill descriptors so Phase 2B's async writer can persist them.
  std::vector<EnqueuedSpillDesc> DrainEnqueuedSpills() {
    std::vector<EnqueuedSpillDesc> out;
    out.swap(enqueued_spills_);
    return out;
  }

  // Computes the longest exact prefix-tree match (bounded by max_match_tokens) and exact page
  // allocation requirement without mutating state.
  PrefixPlan PlanPrefix(const StateTenant& tenant, std::span<const int32_t> tokens,
                        std::span<const ImageSpanDesc> images = {},
                        size_t max_match_tokens = std::numeric_limits<size_t>::max(),
                        std::span<const TenantSpan> chain = {}) const {
    PrefixPlan plan;
    const size_t total_pages = PagesForTokens(tokens.size());
    plan.total_pages_needed = static_cast<uint32_t>(total_pages);
    const size_t full_blocks = std::min(tokens.size(), max_match_tokens) / kKvPageTokens;
    BlockDigest parent_hash{};
    uint32_t parent_node = kInvalidTreeNode;

    for (size_t b = 0; b < full_blocks; ++b) {
      const size_t start = b * kKvPageTokens;
      const auto block_tokens = tokens.subspan(start, kKvPageTokens);
      const BlockDigest img_digest = ComputeBlockImageDigest(images, start, kKvPageTokens);
      const StateTenant& owner = BlockTenant(tenant, chain, b);
      const BlockDigest block_hash = ComputePrefixBlockHash(owner, parent_hash, block_tokens, img_digest);
      const PageKey key{owner, block_hash, img_digest};
      const auto it = hash_index_.find(key);
      if (it == hash_index_.end()) break;
      const TreeNode& node = nodes_[it->second];
      if (!node.alive || node.parent != parent_node) break;
      if (!std::equal(node.tokens.begin(), node.tokens.end(), block_tokens.begin())) break;

      plan.matched_nodes.push_back(it->second);
      plan.matched_page_ids.push_back(node.page_id);
      plan.matched_hashes.push_back(block_hash);
      if (pages_[static_cast<size_t>(node.page_id)].state == PageState::ColdCached) {
        ++plan.cold_matched_pages;
      }
      parent_hash = block_hash;
      parent_node = it->second;
    }

    plan.new_pages_needed = static_cast<uint32_t>(total_pages - plan.matched_nodes.size());
    return plan;
  }

  // Returns true if the planned request can open without preempting any active sequence.
  bool CanAdmitPlan(const PrefixPlan& plan) const noexcept {
    if (config_.max_active_sequences > 0 && sequences_.size() >= config_.max_active_sequences) {
      return false;
    }
    const uint32_t evictable_cold =
        counts_.cold_cached_pages >= plan.cold_matched_pages ? counts_.cold_cached_pages - plan.cold_matched_pages : 0;
    return uint64_t(AllocatableFreePages()) + uint64_t(evictable_cold) >= uint64_t(plan.new_pages_needed);
  }

  // Opens an active sequence, sharing matched prefix pages (up to max_prefix_match_tokens) zero-copy
  // and allocating unmatched blocks. When canonicalize_unmatched=false, unmatched full blocks stay
  // private (active_ref=1, tree_node=kInvalidTreeNode) until the caller finishes writing KV and calls
  // CanonicalizeCompletedBlocks().
  bool OpenSequence(uint64_t seq_id, const StateTenant& tenant, std::span<const int32_t> tokens,
                    std::span<const ImageSpanDesc> images, PoolClock clock, uint64_t admit_order,
                    AdmitResult* out_result = nullptr,
                    size_t max_prefix_match_tokens = std::numeric_limits<size_t>::max(),
                    bool canonicalize_unmatched = true, std::span<const TenantSpan> chain = {}) {
    if (seq_id == 0 || tokens.empty() ||
        tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        sequences_.contains(seq_id)) {
      return false;
    }
    const PrefixPlan plan = PlanPrefix(tenant, tokens, images, max_prefix_match_tokens, chain);
    if (!CanAdmitPlan(plan)) return false;

    ActiveSequence seq;
    seq.request_id = seq_id;
    seq.admit_order = admit_order;
    seq.tenant = tenant;
    seq.chain.assign(chain.begin(), chain.end());
    seq.tokens.assign(tokens.begin(), tokens.end());
    seq.images.assign(images.begin(), images.end());
    seq.page_ids.reserve(plan.total_pages_needed);
    seq.block_hashes.reserve(tokens.size() / kKvPageTokens);

    // 1. Pin matched prefix pages FIRST so subsequent eviction for new pages cannot touch them.
    for (size_t i = 0; i < plan.matched_nodes.size(); ++i) {
      const uint32_t node_id = plan.matched_nodes[i];
      const int32_t page_id = plan.matched_page_ids[i];
      PinTreeNodeActive(node_id, /*promote=*/true);
      seq.page_ids.push_back(page_id);
      seq.block_hashes.push_back(plan.matched_hashes[i]);
      ++stats_.prefix_page_hits;
    }

    // 2. Allocate remaining unmatched full blocks and optional partial tail page.
    uint32_t allocated = 0;
    if (plan.new_pages_needed > 0) {
      const std::vector<int32_t> fresh = AllocateUrgentPages(plan.new_pages_needed, clock);
      if (fresh.size() != plan.new_pages_needed) {
        // Defensive rollback (CanAdmitPlan guarantees fresh.size() == plan.new_pages_needed).
        for (int32_t pid : fresh) ReleaseActivePage(pid, /*keep_in_cache=*/false);
        for (int32_t pid : seq.page_ids) ReleaseActivePage(pid, /*keep_in_cache=*/true);
        return false;
      }

      size_t fresh_idx = 0;
      const size_t full_blocks = tokens.size() / kKvPageTokens;
      for (size_t b = plan.matched_nodes.size(); b < full_blocks; ++b) {
        const int32_t page_id = fresh[fresh_idx++];
        seq.page_ids.push_back(page_id);
        ++stats_.prefix_page_misses;
        if (canonicalize_unmatched) {
          // A bounded restore can leave an identical block beyond the match limit.
          if (CanonicalizeBlockAt(seq, b)) continue;
        } else {
          const auto block_tokens = tokens.subspan(b * kKvPageTokens, kKvPageTokens);
          PageDesc& desc = pages_[static_cast<size_t>(page_id)];
          desc.partial_len = kKvPageTokens;
          std::copy(block_tokens.begin(), block_tokens.end(), desc.partial_tokens.begin());
        }
        ++allocated;
      }

      const size_t rem = tokens.size() % kKvPageTokens;
      if (rem > 0) {
        const int32_t tail_page = fresh[fresh_idx++];
        PageDesc& desc = pages_[static_cast<size_t>(tail_page)];
        desc.partial_len = static_cast<uint32_t>(rem);
        std::copy(tokens.end() - static_cast<std::ptrdiff_t>(rem), tokens.end(), desc.partial_tokens.begin());
        seq.page_ids.push_back(tail_page);
        seq.partial_tokens = static_cast<uint32_t>(rem);
        ++stats_.prefix_page_misses;
        ++allocated;
      }
    }

    seq.mapping_generation = ++mapping_nonce_;
    sequences_.emplace(seq_id, std::move(seq));
    if (out_result) {
      out_result->status = AdmitStatus::Admitted;
      out_result->matched_prefix_pages = static_cast<uint32_t>(plan.matched_nodes.size());
      out_result->matched_prefix_tokens = static_cast<uint32_t>(plan.matched_nodes.size() * kKvPageTokens);
      out_result->allocated_new_pages = allocated;
      out_result->queue_position = 0;
    }
    return true;
  }

  // Zero-copy fork of an active sequence (shares all full and partial pages; CoW triggers on first write).
  bool ForkSequence(uint64_t src_seq_id, uint64_t dst_seq_id, uint64_t admit_order) {
    if (src_seq_id == 0 || dst_seq_id == 0 || sequences_.contains(dst_seq_id)) return false;
    if (config_.max_active_sequences > 0 && sequences_.size() >= config_.max_active_sequences) return false;
    const auto it = sequences_.find(src_seq_id);
    if (it == sequences_.end()) return false;

    // A deferred full block is private. Publishing it from either fork would index
    // the other fork's unwritten page without committing its prefix metadata.
    if (it->second.block_hashes.size() < it->second.tokens.size() / kKvPageTokens) return false;
    ActiveSequence copy = it->second;
    copy.request_id = dst_seq_id;
    copy.mapping_generation = ++mapping_nonce_;
    copy.admit_order = admit_order;
    for (int32_t page_id : copy.page_ids) {
      PageDesc& desc = pages_[static_cast<size_t>(page_id)];
      ++desc.active_ref;
      if (desc.tree_node != kInvalidTreeNode) {
        PromoteNode(desc.tree_node);
      }
    }
    sequences_.emplace(dst_seq_id, std::move(copy));
    return true;
  }

  // Gives a forked sequence its own partial tail page. An engine writes decode rows into the bound tail before
  // AppendTokens commits them, so two sequences must not decode on one tail. The caller copies the rows of cow_copy
  // before the next write. When no page is free, ok is false and the tail stays shared.
  TailPrivateResult MakeTailPrivate(uint64_t seq_id, PoolClock clock) {
    TailPrivateResult res;
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return res;
    ActiveSequence& seq = it->second;
    if (seq.partial_tokens == 0) {
      res.ok = true;
      return res;
    }
    const int32_t old_tail_id = seq.page_ids.back();
    {
      const PageDesc& tail = pages_[static_cast<size_t>(old_tail_id)];
      if (tail.active_ref == 1 && tail.tree_node == kInvalidTreeNode) {
        res.ok = true;
        return res;
      }
    }
    if (uint64_t(AllocatableFreePages()) + uint64_t(counts_.cold_cached_pages) == 0) return res;
    const std::vector<int32_t> fresh = AllocateUrgentPages(1, clock);
    if (fresh.empty()) return res;
    const int32_t tail_id = fresh.front();
    CopyPartialTail(seq, tail_id);
    res.ok = true;
    res.cow_copy = CowCopyDesc{old_tail_id, tail_id, seq.partial_tokens};
    return res;
  }

  // Calculates exact pages required for AppendTokens (worst case before deduplication of full blocks).
  std::optional<uint32_t> PagesNeededToAppend(uint64_t seq_id, size_t new_token_count) const noexcept {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return std::nullopt;
    if (new_token_count == 0) return 0;
    const ActiveSequence& seq = it->second;
    if (seq.partial_tokens > 0) {
      const PageDesc& tail = pages_[static_cast<size_t>(seq.page_ids.back())];
      const bool needs_cow = (tail.active_ref > 1 || tail.tree_node != kInvalidTreeNode);
      const size_t space_in_tail = kKvPageTokens - seq.partial_tokens;
      const size_t after_tail = new_token_count > space_in_tail ? new_token_count - space_in_tail : 0;
      const size_t extra_pages = PagesForTokens(after_tail);
      return static_cast<uint32_t>((needs_cow ? 1 : 0) + extra_pages);
    }
    return static_cast<uint32_t>(PagesForTokens(new_token_count));
  }

  // Appends tokens to an active sequence with Copy-on-Write on shared/indexed partial pages and
  // optional prefix-tree canonicalization on completed 64-token page boundaries.
  // Passing canonicalize_completed=false keeps newly completed decode pages private until a
  // post-decode rebase (FinishTail) makes their KV values canonical for prefix sharing.
  GrowResult AppendTokens(uint64_t seq_id, std::span<const int32_t> new_tokens, PoolClock clock,
                          bool canonicalize_completed = true) {
    GrowResult res;
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
      res.status = GrowStatus::UnknownSequence;
      return res;
    }
    if (new_tokens.empty()) {
      res.status = GrowStatus::Ok;
      return res;
    }

    ActiveSequence& seq = it->second;
    const size_t max_tokens = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (new_tokens.size() > max_tokens - seq.tokens.size()) {
      res.status = GrowStatus::ExceedsPoolCapacity;
      return res;
    }
    const size_t final_pages = PagesForTokens(seq.tokens.size() + new_tokens.size());
    if (final_pages > counts_.total_pages) {
      res.status = GrowStatus::ExceedsPoolCapacity;
      return res;
    }

    const uint32_t need = *PagesNeededToAppend(seq_id, new_tokens.size());
    std::vector<int32_t> fresh;
    if (need > 0) {
      const uint64_t evictable = uint64_t(AllocatableFreePages()) + uint64_t(counts_.cold_cached_pages);
      if (evictable < need) {
        res.status = GrowStatus::WaitForSpill;
        return res;
      }

      fresh = AllocateUrgentPages(need, clock);
      if (fresh.size() != need) {
        for (int32_t pid : fresh) ReleaseActivePage(pid, /*keep_in_cache=*/false);
        res.status = GrowStatus::WaitForSpill;
        return res;
      }
    }

    size_t fresh_idx = 0;
    size_t tok_idx = 0;

    // 1. Handle existing partial tail page (with Copy-on-Write if shared or indexed).
    if (seq.partial_tokens > 0) {
      const int32_t old_tail_id = seq.page_ids.back();
      PageDesc& old_tail = pages_[static_cast<size_t>(old_tail_id)];
      if (old_tail.active_ref > 1 || old_tail.tree_node != kInvalidTreeNode) {
        const int32_t cow_page = fresh[fresh_idx++];
        CopyPartialTail(seq, cow_page);
        ++res.cow_copies;
        ++res.allocated_pages;
        res.cow_copy = CowCopyDesc{old_tail_id, cow_page, seq.partial_tokens};
      }

      const int32_t tail_id = seq.page_ids.back();
      PageDesc& tail = pages_[static_cast<size_t>(tail_id)];
      const size_t take = std::min(new_tokens.size(), size_t(kKvPageTokens - seq.partial_tokens));
      for (size_t i = 0; i < take; ++i) {
        tail.partial_tokens[seq.partial_tokens + i] = new_tokens[tok_idx + i];
        seq.tokens.push_back(new_tokens[tok_idx + i]);
      }
      seq.partial_tokens += static_cast<uint32_t>(take);
      tail.partial_len = seq.partial_tokens;
      tok_idx += take;

      if (seq.partial_tokens == kKvPageTokens) {
        if (canonicalize_completed) {
          bool tail_dedup = false;
          res.deduplicated_pages += CanonicalizeUpToTail(seq, tail_dedup);
          if (tail_dedup && res.cow_copy.has_value() && res.cow_copy->dst_page_id == tail_id) {
            res.cow_copy.reset();
          }
        }
        seq.partial_tokens = 0;
      }
    }

    // 2. Append any remaining full 64-token blocks and final partial tail.
    while (tok_idx < new_tokens.size()) {
      const size_t remain = new_tokens.size() - tok_idx;
      const size_t take = std::min(remain, size_t(kKvPageTokens));
      const int32_t page_id = fresh[fresh_idx++];
      PageDesc& desc = pages_[static_cast<size_t>(page_id)];
      for (size_t i = 0; i < take; ++i) {
        desc.partial_tokens[i] = new_tokens[tok_idx + i];
        seq.tokens.push_back(new_tokens[tok_idx + i]);
      }
      desc.partial_len = static_cast<uint32_t>(take);
      seq.page_ids.push_back(page_id);
      seq.mapping_generation = ++mapping_nonce_;
      ++res.allocated_pages;
      tok_idx += take;

      if (take == kKvPageTokens) {
        if (canonicalize_completed) {
          bool tail_dedup = false;
          res.deduplicated_pages += CanonicalizeUpToTail(seq, tail_dedup);
        }
        seq.partial_tokens = 0;
      } else {
        seq.partial_tokens = static_cast<uint32_t>(take);
      }
    }

    // Release any unused pre-allocated pages (defensive; fresh_idx always equals need).
    while (fresh_idx < fresh.size()) {
      ReleaseActivePage(fresh[fresh_idx++], /*keep_in_cache=*/false);
    }
    res.status = GrowStatus::Ok;
    return res;
  }

  // Changes the tenants of blocks that are still private. The caller learns the later ones as it writes rows.
  void SetSequenceChain(uint64_t seq_id, TenantChain chain) {
    ActiveSequence& seq = sequences_.at(seq_id);
    for (size_t b = 0; b < seq.block_hashes.size(); ++b) {
      if (BlockTenant(seq.tenant, seq.chain, b) != BlockTenant(seq.tenant, chain, b))
        throw std::logic_error("a published block cannot change its tenant");
    }
    seq.chain = std::move(chain);
  }

  // Canonicalizes any full 64-token pages that were kept private (e.g. during prefill before
  // kernels finish writing, or during decode before FinishTail rebases GEMV rows to WMMA rounding).
  // Returns the number of local private pages that deduplicated against existing prefix-tree nodes.
  uint32_t CanonicalizeCompletedBlocks(uint64_t seq_id, size_t max_blocks = std::numeric_limits<size_t>::max()) {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return 0;
    ActiveSequence& seq = it->second;
    const size_t full_blocks = std::min(seq.tokens.size() / kKvPageTokens, max_blocks);
    uint32_t dedup = 0;
    while (seq.block_hashes.size() < full_blocks) {
      if (CanonicalizeBlockAt(seq, seq.block_hashes.size())) ++dedup;
    }
    return dedup;
  }

  // Persisted daily wear ledger and auxiliary async write budget helpers (e.g. O(1) GDP checkpoints).
  void RestoreDailyWrittenBytes(uint64_t day_id, uint64_t written_bytes) noexcept {
    spill_budget_.RestoreDailyWrittenBytes(day_id, written_bytes);
  }
  SpillDecision TryReserveAuxiliarySpill(uint64_t bytes, PoolClock clock, SpillTicket& ticket_out) {
    return spill_budget_.TryReserveAuxiliaryWrite(bytes, clock.now_s, clock.day_id, clock.nvme_temp_c, ticket_out);
  }
  bool CompleteAuxiliarySpill(SpillTicket& ticket, bool succeeded) noexcept {
    return spill_budget_.Complete(ticket, succeeded);
  }

  // Attaches an O(1) GDP recurrent state checkpoint to a full 64-token prefix node of an active sequence.
  bool AttachGdpCheckpoint(uint64_t seq_id, size_t logical_full_page_index, uint64_t checkpoint_id,
                           uint64_t bytes = kNemoGdpCheckpointBytes) {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return false;
    const ActiveSequence& seq = it->second;
    const size_t full_pages = seq.tokens.size() / kKvPageTokens;
    if (logical_full_page_index >= full_pages) return false;
    const int32_t page_id = seq.page_ids[logical_full_page_index];
    const uint32_t node_id = pages_[static_cast<size_t>(page_id)].tree_node;
    if (node_id == kInvalidTreeNode) return false;

    TreeNode& node = nodes_[node_id];
    if (node.gdp_checkpoint.has_value()) {
      gdp_checkpoint_bytes_ -= node.gdp_checkpoint->bytes;
    } else {
      ++gdp_checkpoint_count_;
    }
    node.gdp_checkpoint = GdpCheckpointMeta{
        checkpoint_id,
        static_cast<uint32_t>((logical_full_page_index + 1) * kKvPageTokens),
        bytes,
    };
    if (node.proven) QueueWriteThrough(node_id);
    gdp_checkpoint_bytes_ = KvSaturatingAdd(gdp_checkpoint_bytes_, bytes);
    ++stats_.gdp_checkpoints_attached;
    return true;
  }

  // Queries the GDP checkpoint attached to a prefix-tree node (e.g. from PlanPrefix::matched_nodes).
  std::optional<GdpCheckpointMeta> GetNodeGdpCheckpoint(uint32_t node_id) const noexcept {
    if (node_id >= nodes_.size() || !nodes_[node_id].alive) return std::nullopt;
    return nodes_[node_id].gdp_checkpoint;
  }

  // The prefix-tree key of a sequence's full page, or nullopt if that page is not in the tree.
  std::optional<PageKey> SequenceBlockKey(uint64_t seq_id, size_t logical_full_page_index) const {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return std::nullopt;
    const ActiveSequence& seq = it->second;
    if (logical_full_page_index >= seq.tokens.size() / kKvPageTokens) return std::nullopt;
    const uint32_t node_id = pages_[static_cast<size_t>(seq.page_ids[logical_full_page_index])].tree_node;
    if (node_id == kInvalidTreeNode || !nodes_[node_id].alive) return std::nullopt;
    return nodes_[node_id].key;
  }

  // True while the prefix tree holds a page with this key. Leaves evict first, so a live node
  // implies that its whole prefix chain is live too.
  bool HasPrefixKey(const PageKey& key) const {
    const auto it = hash_index_.find(key);
    return it != hash_index_.end() && nodes_[it->second].alive;
  }

  // Queries the GDP checkpoint attached to a sequence's matched full page (if present).
  std::optional<GdpCheckpointMeta> GetGdpCheckpoint(uint64_t seq_id, size_t logical_full_page_index) const {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return std::nullopt;
    const ActiveSequence& seq = it->second;
    const size_t full_pages = seq.tokens.size() / kKvPageTokens;
    if (logical_full_page_index >= full_pages) return std::nullopt;
    const int32_t page_id = seq.page_ids[logical_full_page_index];
    const uint32_t node_id = pages_[static_cast<size_t>(page_id)].tree_node;
    if (node_id == kInvalidTreeNode) return std::nullopt;
    return nodes_[node_id].gdp_checkpoint;
  }

  // Attaches an O(1) GDP recurrent state checkpoint to an existing ColdCached or Active prefix node by key.
  bool AttachGdpCheckpointByKey(const PageKey& key, uint32_t token_pos, uint64_t checkpoint_id,
                                uint64_t bytes = kNemoGdpCheckpointBytes) {
    const auto it = hash_index_.find(key);
    if (it == hash_index_.end()) return false;
    TreeNode& node = nodes_[it->second];
    if (!node.alive) return false;
    if (node.gdp_checkpoint.has_value()) {
      gdp_checkpoint_bytes_ -= node.gdp_checkpoint->bytes;
    } else {
      ++gdp_checkpoint_count_;
    }
    node.gdp_checkpoint = GdpCheckpointMeta{checkpoint_id, token_pos, bytes};
    gdp_checkpoint_bytes_ = KvSaturatingAdd(gdp_checkpoint_bytes_, bytes);
    ++stats_.gdp_checkpoints_attached;
    return true;
  }

  // Inserts a full 64-token page reloaded from the SSD spill tier into ColdCached.
  // Caller populates physical page `out_page_id` before opening any sequence that reads it.
  bool ReloadColdPage(const StateTenant& tenant, std::span<const int32_t> full_prefix_tokens,
                      std::span<const ImageSpanDesc> images, PoolClock clock, int32_t& out_page_id,
                      bool* already_present = nullptr) {
    out_page_id = kInvalidPageId;
    if (already_present) *already_present = false;
    if (full_prefix_tokens.empty() || (full_prefix_tokens.size() % kKvPageTokens) != 0) return false;
    const size_t start = full_prefix_tokens.size() - kKvPageTokens;
    const auto plan = PlanPrefix(tenant, full_prefix_tokens.first(start), images);
    if (plan.matched_nodes.size() != start / kKvPageTokens) return false;
    uint32_t parent = plan.matched_nodes.empty() ? kInvalidTreeNode : plan.matched_nodes.back();
    const BlockDigest hash = plan.matched_hashes.empty() ? BlockDigest{} : plan.matched_hashes.back();
    const auto block = full_prefix_tokens.last(kKvPageTokens);
    const auto image = ComputeBlockImageDigest(images, start, kKvPageTokens);
    const PageKey key{tenant, ComputePrefixBlockHash(tenant, hash, block, image), image};
    return ReloadColdPageAfter(parent, key, block, clock, out_page_id, already_present);
  }

  // Start at the last node matched by PlanPrefix (or kInvalidTreeNode for an empty prefix).
  // Advance only on success, including when another reload already inserted the page.
  // The first page of a tenant span needs `base`, the tenant of its parent.
  bool ReloadColdPageAfter(uint32_t& parent, const PageKey& key, std::span<const int32_t> block,
                           PoolClock clock, int32_t& out_page_id, bool* already_present = nullptr) {
    return RestoreColdPageAfter(parent, key, block, clock, [](int32_t) {}, &out_page_id, already_present);
  }

  // Publish a cold page only after the backend has populated it. A failed copy must
  // leave the caller's cursor and the prefix index at the last complete block.
  template<class Restore>
  bool RestoreColdPageAfter(uint32_t& parent, const PageKey& key, std::span<const int32_t> block,
                            PoolClock clock, Restore restore, int32_t* out_page_id = nullptr,
                            bool* already_present = nullptr, const StateTenant* base = nullptr) {
    if (out_page_id) *out_page_id = kInvalidPageId;
    if (already_present) *already_present = false;
    if (block.size() != kKvPageTokens) return false;

    // Node slots can be recycled. Verify the spill key against the live parent before allocating.
    BlockDigest parent_hash{};
    if (parent != kInvalidTreeNode) {
      if (parent >= nodes_.size() || !nodes_[parent].alive) return false;
      const StateTenant& owner = nodes_[parent].key.tenant;
      if (owner != key.tenant && !(base && owner == *base)) return false;
      parent_hash = nodes_[parent].key.prefix_block_hash;
    }
    if (ComputePrefixBlockHash(key.tenant, parent_hash, block, key.image_digest) != key.prefix_block_hash) return false;
    if (const auto it = hash_index_.find(key); it != hash_index_.end()) {
      const TreeNode& existing = nodes_[it->second];
      if (!existing.alive || existing.parent != parent ||
          !std::equal(existing.tokens.begin(), existing.tokens.end(), block.begin())) return false;
      parent = it->second;
      if (out_page_id) *out_page_id = existing.page_id;
      if (already_present) *already_present = true;
      return true;
    }

    RestartColdAge(parent);
    // Only cold leaves can be evicted. Pinning the parent protects the entire ancestor chain.
    const bool pin_parent = parent != kInvalidTreeNode && AllocatableFreePages() == 0;
    if (pin_parent) PinTreeNodeActive(parent, /*promote=*/false);
    const auto fresh = AllocateUrgentPages(1, clock);
    if (pin_parent) ReleaseActivePage(nodes_[parent].page_id, /*keep_in_cache=*/true);
    if (fresh.empty()) return false;

    const int32_t pid = fresh.front();
    try {
      restore(pid);
    } catch (...) {
      ReleaseActivePage(pid, /*keep_in_cache=*/false);
      throw;
    }
    parent = AttachFullPageToTree(pid, key.tenant, parent, key.prefix_block_hash, key.image_digest, block);
    ReleaseActivePage(pid, /*keep_in_cache=*/true);
    if (out_page_id) *out_page_id = pid;
    return true;
  }

  // Releases an active sequence. Full indexed prefix pages become ColdCached when keep_in_cache is true;
  // unindexed partial pages return directly to Free.
  bool ReleaseSequence(uint64_t seq_id, bool keep_in_cache = true) {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return false;
    // Release from tip toward root so children detach cleanly before parents if keep_in_cache is false.
    const auto page_ids = std::move(it->second.page_ids);
    sequences_.erase(it);
    for (auto rit = page_ids.rbegin(); rit != page_ids.rend(); ++rit) {
      ReleaseActivePage(*rit, keep_in_cache);
    }
    return true;
  }

  // Snapshots a live sequence's full token and image state (used before LIFO preemption).
  std::optional<SequenceRequest> SnapshotSequenceRequest(uint64_t seq_id, uint32_t max_new_tokens = 0) const {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return std::nullopt;
    SequenceRequest req;
    req.request_id = it->second.request_id;
    req.tenant = it->second.tenant;
    req.prompt_tokens = it->second.tokens;
    req.images = it->second.images;
    req.chain = it->second.chain;
    req.max_new_tokens = max_new_tokens;
    return req;
  }

  // Returns the newest active sequence ID (LIFO) excluding `exclude_seq_id` (0 = none excluded).
  std::optional<uint64_t> NewestActiveSequence(uint64_t exclude_seq_id = 0) const noexcept {
    std::optional<uint64_t> best;
    uint64_t best_order = 0;
    for (const auto& [id, seq] : sequences_) {
      if (id == exclude_seq_id) continue;
      if (!best.has_value() || seq.admit_order > best_order) {
        best = id;
        best_order = seq.admit_order;
      }
    }
    return best;
  }

  // Returns the GPU-compatible PageTableView for an active sequence.
  PageTableView GetPageTableView(uint64_t seq_id) const {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return {};
    return PageTableView{
        it->second.page_ids.data(),
        static_cast<int32_t>(it->second.page_ids.size()),
        static_cast<int32_t>(it->second.tokens.size()),
        it->second.mapping_generation,
    };
  }

  // Returns read-only metadata for an active sequence.
  std::optional<ActiveSequenceView> GetSequenceView(uint64_t seq_id) const {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return std::nullopt;
    return ActiveSequenceView{
        it->second.request_id,
        it->second.admit_order,
        it->second.tenant,
        it->second.tokens.size(),
        it->second.page_ids.size(),
        it->second.partial_tokens,
    };
  }

  // Evicts one cold leaf (probation first, then LRU protected) in O(1).
  // When allow_spill is true, reserve space through SpillBudget before queuing the victim.
  EvictResult EvictOneColdLeaf(PoolClock clock, bool allow_spill = true) {
    EvictResult out;
    if (allow_spill && ColdLeafCount() != 0) {
      const uint32_t victim = probation_leaves_.empty() ? protected_leaves_.front() : probation_leaves_.front();
      const auto& checkpoint = nodes_[victim].gdp_checkpoint;
      // Background eviction can wait for checkpoint space. Urgent allocation remains nonblocking.
      if (checkpoint && spill_budget_.CheckpointQueueBusy(checkpoint->bytes)) {
        QueueWriteThrough(victim);
        return out;
      }
    }
    uint32_t node_id = kInvalidTreeNode;
    if (!probation_leaves_.empty()) {
      node_id = probation_leaves_.front();
      probation_leaves_.pop_front();
      out.from_probation = true;
      ++stats_.probation_evictions;
    } else if (!protected_leaves_.empty()) {
      node_id = protected_leaves_.front();
      protected_leaves_.pop_front();
      out.from_probation = false;
      ++stats_.protected_evictions;
    } else {
      return out;
    }

    TreeNode& node = nodes_[node_id];
    node.in_eviction_list = EvictionTier::None;
    const int32_t page_id = node.page_id;
    const PageKey key = node.key;
    out.evicted_gdp_checkpoint = DetachColdLeafNode(node_id);

    PageDesc& page = pages_[static_cast<size_t>(page_id)];
    page.tree_node = kInvalidTreeNode;
    page.partial_len = 0;

    out.evicted = true;
    out.page_id = page_id;
    ++stats_.cold_evictions;

    if (!allow_spill) {
      TransitionColdToFree(page_id);
      out.bypassed_spill = true;
      ++stats_.urgent_spill_bypasses;
      return out;
    }

    SpillTicket ticket;
    const SpillDecision decision =
        spill_budget_.TryEnqueue(config_.page_bytes, clock.now_s, clock.day_id, clock.nvme_temp_c, ticket);
    out.spill_decision = decision;

    if (decision == SpillDecision::Enqueue) {
      ClearColdAge(page_id);
      page.state = PageState::Spilling;
      --counts_.cold_cached_pages;
      ++counts_.spilling_pages;
      SegmentDesc& seg = SegmentForPage(page_id);
      --seg.pages_cold;
      ++seg.pages_spilling;
      spilling_.emplace(page_id, SpillingEntry{key, ticket});
      enqueued_spills_.push_back(EnqueuedSpillDesc{page_id, key, out.evicted_gdp_checkpoint, !out.from_probation});
      ++stats_.spills_enqueued;
    } else {
      TransitionColdToFree(page_id);
    }
    return out;
  }

  SpillDecision TryReservePageWriteThrough(PoolClock clock, SpillTicket& ticket_out) {
    return spill_budget_.TryReserveWriteThrough(config_.page_bytes, clock.now_s, clock.day_id,
                                               clock.nvme_temp_c, ticket_out);
  }

  // Recheck protected pages at shutdown: disk eviction or a failed async write can invalidate a prior enqueue.
  void QueueShutdownWriteThroughs(bool include_probation) {
    for (uint32_t id = 0; id < nodes_.size(); ++id) {
      const auto& node = nodes_[id];
      if (node.alive && node.proven) QueueWriteThrough(id);
    }
    if (!include_probation) return;
    for (uint32_t id = 0; id < nodes_.size(); ++id) {
      const auto& node = nodes_[id];
      if (node.alive && !node.proven && pages_[size_t(node.page_id)].state == PageState::ColdCached) {
        QueueWriteThrough(id);
      }
    }
  }

  // A page and its checkpoint are independent writes. Keep the node queued until both have reservations.
  template<class Enqueue>
  void DrainProvenWriteThroughs(Enqueue enqueue) {
    if (write_through_nodes_.empty()) return;
    std::vector<uint32_t> remaining;
    remaining.reserve(write_through_nodes_.size());
    bool stopped = false;
    for (uint32_t id : write_through_nodes_) {
      TreeNode& node = nodes_[id];
      if (!node.alive || !node.write_through_queued) continue;
      if (!stopped && pages_[size_t(node.page_id)].state == PageState::ColdCached) {
        if (enqueue(EnqueuedSpillDesc{node.page_id, node.key, node.gdp_checkpoint, node.proven})) {
          node.write_through_queued = false;
          continue;
        }
        stopped = true;
      }
      remaining.push_back(id);
    }
    write_through_nodes_.swap(remaining);
  }

  // Completes an async SSD spill for `page_id`, returning the physical page to Free in O(1).
  bool CompleteSpill(int32_t page_id, bool succeeded) {
    const auto it = spilling_.find(page_id);
    if (it == spilling_.end()) return false;
    SpillTicket ticket = it->second.ticket;
    spilling_.erase(it);

    spill_budget_.Complete(ticket, succeeded);
    PageDesc& page = pages_[static_cast<size_t>(page_id)];
    page.state = PageState::Free;
    page.active_ref = 0;
    page.tree_node = kInvalidTreeNode;
    page.partial_len = 0;
    --counts_.spilling_pages;
    ++counts_.free_pages;
    SegmentDesc& seg = SegmentForPage(page_id);
    --seg.pages_spilling;
    ++seg.pages_free;
    seg.free_list.push_back(page_id);
    if (succeeded) ++stats_.spills_completed;
    else ++stats_.spills_failed;
    return true;
  }

  // Notes a preemption event in pool telemetry (called by FifoAdmissionController).
  void RecordPreemption() noexcept { ++stats_.preemptions; }

  // Exhaustive O(total_pages + nodes + active_pages) invariant verifier for unit tests and fuzzing.
  // Throws std::logic_error on the first invariant violation.
  void CheckInvariants() const {
    if (!counts_.Conserved()) {
      throw std::logic_error("page conservation invariant violated");
    }

    uint32_t seen_free = 0, seen_active = 0, seen_cold = 0, seen_spilling = 0;
    std::vector<uint32_t> computed_refs(counts_.total_pages, 0);

    for (const auto& [seq_id, seq] : sequences_) {
      if (seq_id == 0 || seq.request_id != seq_id || seq.tokens.empty()) {
        throw std::logic_error("active sequence metadata corrupted");
      }
      const size_t expected_pages = PagesForTokens(seq.tokens.size());
      if (seq.page_ids.size() != expected_pages) {
        throw std::logic_error("active sequence page count mismatch");
      }
      const size_t full_blocks = seq.tokens.size() / kKvPageTokens;
      if (seq.block_hashes.size() > full_blocks) {
        throw std::logic_error("active sequence block_hashes size mismatch");
      }
      if (seq.partial_tokens != static_cast<uint32_t>(seq.tokens.size() % kKvPageTokens)) {
        throw std::logic_error("active sequence partial_tokens mismatch");
      }
      std::unordered_set<int32_t> unique_in_seq;
      uint32_t expected_parent = kInvalidTreeNode;
      for (size_t i = 0; i < seq.page_ids.size(); ++i) {
        const int32_t pid = seq.page_ids[i];
        if (pid < 0 || static_cast<uint32_t>(pid) >= counts_.total_pages) {
          throw std::logic_error("active sequence references out-of-range page");
        }
        if (!unique_in_seq.insert(pid).second) {
          throw std::logic_error("active sequence references duplicate page");
        }
        const PageDesc& p = pages_[static_cast<size_t>(pid)];
        if (p.state != PageState::Active) {
          throw std::logic_error("active sequence references non-Active page (use-after-evict)");
        }
        ++computed_refs[static_cast<size_t>(pid)];
        if (i < seq.block_hashes.size()) {
          if (p.tree_node == kInvalidTreeNode) {
            throw std::logic_error("committed full page missing prefix-tree node");
          }
          const TreeNode& node = nodes_[p.tree_node];
          if (!node.alive || node.page_id != pid || node.parent != expected_parent) {
            throw std::logic_error("prefix-tree parent linkage mismatch");
          }
          if (node.key.tenant != BlockTenant(seq.tenant, seq.chain, i)) {
            throw std::logic_error("tenant isolation violated in active sequence");
          }
          const auto tok_span = std::span<const int32_t>(seq.tokens).subspan(i * kKvPageTokens, kKvPageTokens);
          if (!std::equal(node.tokens.begin(), node.tokens.end(), tok_span.begin())) {
            throw std::logic_error("token content mismatch in active prefix page");
          }
          const BlockDigest img_d = ComputeBlockImageDigest(seq.images, i * kKvPageTokens, kKvPageTokens);
          if (node.key.image_digest != img_d) {
            throw std::logic_error("image digest isolation violated in active sequence");
          }
          expected_parent = p.tree_node;
        } else if (i < full_blocks) {
          if (p.tree_node != kInvalidTreeNode) {
            throw std::logic_error("deferred full decode page unexpectedly indexed in prefix tree");
          }
        } else {
          if (p.tree_node != kInvalidTreeNode) {
            throw std::logic_error("partial tail page unexpectedly indexed in prefix tree");
          }
          if (p.partial_len != seq.partial_tokens) {
            throw std::logic_error("partial tail page length mismatch");
          }
        }
      }
    }

    uint32_t seen_expired = 0;
    std::vector<uint32_t> segment_expired(segments_.size(), 0);
    for (uint32_t pid = 0; pid < counts_.total_pages; ++pid) {
      const PageDesc& p = pages_[pid];
      if (p.state != PageState::ColdCached && (p.expired || p.cold_since_s >= 0.0)) {
        throw std::logic_error("page outside ColdCached has a cold age");
      }
      if (p.expired) {
        ++seen_expired;
        ++segment_expired[pid / pages_per_segment_];
      }
      if (p.active_ref != computed_refs[pid]) {
        throw std::logic_error("active_ref does not equal exact active sequence count");
      }
      switch (p.state) {
        case PageState::Free:
          ++seen_free;
          if (p.active_ref != 0 || p.tree_node != kInvalidTreeNode) {
            throw std::logic_error("Free page still has active_ref or tree_node");
          }
          break;
        case PageState::Active:
          ++seen_active;
          if (p.active_ref == 0) {
            throw std::logic_error("Active page has active_ref == 0");
          }
          break;
        case PageState::ColdCached:
          ++seen_cold;
          if (p.active_ref != 0 || p.tree_node == kInvalidTreeNode) {
            throw std::logic_error("ColdCached page has active_ref != 0 or missing tree_node");
          }
          break;
        case PageState::Spilling:
          ++seen_spilling;
          if (p.active_ref != 0 || p.tree_node != kInvalidTreeNode) {
            throw std::logic_error("Spilling page has active_ref != 0 or tree_node");
          }
          if (!spilling_.contains(static_cast<int32_t>(pid))) {
            throw std::logic_error("Spilling page missing from spilling map");
          }
          break;
      }
    }

    if (seen_free != counts_.free_pages || seen_active != counts_.active_unique_pages ||
        seen_cold != counts_.cold_cached_pages || seen_spilling != counts_.spilling_pages) {
      throw std::logic_error("cached PoolCounts disagree with page scan");
    }

    bool expired_ok = seen_expired == expired_cold_pages_;
    for (size_t s = 0; s < segments_.size(); ++s) expired_ok &= segments_[s].pages_expired == segment_expired[s];
    if (!expired_ok) throw std::logic_error("expired page counts disagree with page scan");

    if (segments_.size() * size_t(pages_per_segment_) != size_t(counts_.total_pages)) {
      throw std::logic_error("segment count * pages_per_segment disagrees with total_pages");
    }
    std::unordered_set<int32_t> free_seen;
    uint32_t seg_sum_free = 0, seg_sum_active = 0, seg_sum_cold = 0, seg_sum_spilling = 0;
    for (uint32_t s = 0; s < segments_.size(); ++s) {
      const SegmentDesc& seg = segments_[s];
      uint32_t sf = 0, sa = 0, sc = 0, ss = 0;
      const uint32_t base = s * pages_per_segment_;
      for (uint32_t off = 0; off < pages_per_segment_; ++off) {
        switch (pages_[base + off].state) {
          case PageState::Free: ++sf; break;
          case PageState::Active: ++sa; break;
          case PageState::ColdCached: ++sc; break;
          case PageState::Spilling: ++ss; break;
        }
      }
      if (sf != seg.pages_free || sa != seg.pages_active || sc != seg.pages_cold || ss != seg.pages_spilling) {
        throw std::logic_error("segment cached page counts disagree with page scan");
      }
      if (seg.free_list.size() != seg.pages_free) {
        throw std::logic_error("segment free_list size disagrees with segment pages_free");
      }
      for (int32_t pid : seg.free_list) {
        if (pid < static_cast<int32_t>(base) || pid >= static_cast<int32_t>(base + pages_per_segment_) ||
            pages_[static_cast<size_t>(pid)].state != PageState::Free || !free_seen.insert(pid).second) {
          throw std::logic_error("segment free_list contains invalid or duplicate page");
        }
      }
      seg_sum_free += sf;
      seg_sum_active += sa;
      seg_sum_cold += sc;
      seg_sum_spilling += ss;
    }
    if (seg_sum_free != counts_.free_pages || seg_sum_active != counts_.active_unique_pages ||
        seg_sum_cold != counts_.cold_cached_pages || seg_sum_spilling != counts_.spilling_pages) {
      throw std::logic_error("sum of segment counts disagrees with global PoolCounts");
    }

    if (spilling_.size() != counts_.spilling_pages || spill_budget_.PendingPages() != counts_.spilling_pages) {
      throw std::logic_error("spilling count disagrees with SpillBudget::PendingPages");
    }

    size_t expected_probation = 0, expected_protected = 0;
    size_t alive_nodes = 0;
    size_t gdp_count = 0;
    uint64_t gdp_bytes = 0;
    for (uint32_t nid = 0; nid < nodes_.size(); ++nid) {
      const TreeNode& n = nodes_[nid];
      if (!n.alive) continue;
      ++alive_nodes;
      const PageDesc& p = pages_[static_cast<size_t>(n.page_id)];
      if (p.tree_node != nid) {
        throw std::logic_error("tree node and page descriptor back-pointer mismatch");
      }
      if (p.state != PageState::Active && p.state != PageState::ColdCached) {
        throw std::logic_error("alive tree node points to Free or Spilling page");
      }
      if (n.parent != kInvalidTreeNode) {
        // Eviction of an expired page takes its descendants, so they must be expired too.
        const PageDesc& up = pages_[static_cast<size_t>(nodes_[n.parent].page_id)];
        if ((up.expired && !p.expired) || (up.cold_since_s >= 0.0 && (p.cold_since_s < 0.0 || p.cold_since_s > up.cold_since_s))) {
          throw std::logic_error("prefix page is older than its descendant");
        }
      }
      if (n.gdp_checkpoint.has_value()) {
        ++gdp_count;
        gdp_bytes = KvSaturatingAdd(gdp_bytes, n.gdp_checkpoint->bytes);
      }
      const bool should_be_leaf = (p.state == PageState::ColdCached && n.children.empty());
      if (should_be_leaf) {
        if (n.proven) {
          if (n.in_eviction_list != EvictionTier::Protected) {
            throw std::logic_error("proven cold leaf missing from protected eviction list");
          }
          ++expected_protected;
        } else {
          if (n.in_eviction_list != EvictionTier::Probation) {
            throw std::logic_error("unproven cold leaf missing from probation eviction list");
          }
          ++expected_probation;
        }
      } else if (n.in_eviction_list != EvictionTier::None) {
        throw std::logic_error("non-cold-leaf node present in eviction list");
      }
    }

    if (alive_nodes != hash_index_.size()) {
      throw std::logic_error("alive prefix-tree node count disagrees with hash_index");
    }
    if (probation_leaves_.size() != expected_probation || protected_leaves_.size() != expected_protected) {
      throw std::logic_error("eviction list size disagrees with cold leaf scan");
    }
    if (counts_.cold_cached_pages > 0 && probation_leaves_.empty() && protected_leaves_.empty()) {
      throw std::logic_error("ColdCached pages exist with zero evictable cold leaves");
    }
    if (gdp_count != gdp_checkpoint_count_ || gdp_bytes != gdp_checkpoint_bytes_) {
      throw std::logic_error("GDP checkpoint accounting mismatch");
    }
  }

  static constexpr size_t PagesForTokens(size_t token_count) noexcept {
    return token_count == 0 ? 0 : (token_count - 1) / kKvPageTokens + 1;
  }

 private:
  enum class EvictionTier : uint8_t { None = 0, Probation = 1, Protected = 2 };

  struct PageDesc {
    PageState state = PageState::Free;
    uint32_t active_ref = 0;
    uint32_t tree_node = kInvalidTreeNode;
    uint32_t partial_len = 0;
    double cold_since_s = -1.0;  // First ExpireColdPages call that saw this page cold.
    bool expired = false;
    std::array<int32_t, kKvPageTokens> partial_tokens{};
  };

  struct TreeNode {
    bool alive = false;
    bool proven = false;
    bool write_through_queued = false;
    int32_t page_id = kInvalidPageId;
    uint32_t parent = kInvalidTreeNode;
    PageKey key{};
    std::array<int32_t, kKvPageTokens> tokens{};
    std::vector<uint32_t> children;
    std::optional<GdpCheckpointMeta> gdp_checkpoint;
    EvictionTier in_eviction_list = EvictionTier::None;
    std::list<uint32_t>::iterator list_it{};
  };

  struct SpillingEntry {
    PageKey key{};
    SpillTicket ticket{};
  };

  struct ActiveSequence {
    uint64_t request_id = 0;
    uint64_t admit_order = 0;
    StateTenant tenant = kLocalTenant;
    TenantChain chain;
    std::vector<int32_t> tokens;
    std::vector<ImageSpanDesc> images;
    // Change the generation with every physical ID edit, including same-length
    // replacements. Token writes within a private page keep the binding valid.
    std::vector<int32_t> page_ids;
    uint64_t mapping_generation = 0;
    std::vector<BlockDigest> block_hashes;
    uint32_t partial_tokens = 0;
  };

  void RemoveFromEvictionList(uint32_t node_id) noexcept {
    TreeNode& node = nodes_[node_id];
    if (node.in_eviction_list == EvictionTier::Probation) {
      probation_leaves_.erase(node.list_it);
    } else if (node.in_eviction_list == EvictionTier::Protected) {
      protected_leaves_.erase(node.list_it);
    }
    node.in_eviction_list = EvictionTier::None;
  }

  void AddToEvictionListIfColdLeaf(uint32_t node_id) {
    TreeNode& node = nodes_[node_id];
    if (!node.alive || node.in_eviction_list != EvictionTier::None) return;
    const PageDesc& page = pages_[static_cast<size_t>(node.page_id)];
    if (page.state != PageState::ColdCached || !node.children.empty()) return;
    if (node.proven) {
      protected_leaves_.push_back(node_id);
      node.list_it = std::prev(protected_leaves_.end());
      node.in_eviction_list = EvictionTier::Protected;
    } else {
      probation_leaves_.push_back(node_id);
      node.list_it = std::prev(probation_leaves_.end());
      node.in_eviction_list = EvictionTier::Probation;
    }
  }

  void QueueWriteThrough(uint32_t node_id) {
    TreeNode& node = nodes_[node_id];
    if (node.write_through_queued) return;
    write_through_nodes_.push_back(node_id);
    node.write_through_queued = true;
  }

  void PromoteNode(uint32_t node_id) {
    TreeNode& node = nodes_[node_id];
    if (!node.alive || node.proven) return;
    node.proven = true;
    ++stats_.probation_promotions;
    QueueWriteThrough(node_id);
    if (node.in_eviction_list == EvictionTier::Probation) {
      probation_leaves_.erase(node.list_it);
      protected_leaves_.push_back(node_id);
      node.list_it = std::prev(protected_leaves_.end());
      node.in_eviction_list = EvictionTier::Protected;
    }
  }

  struct SegmentDesc {
    SegmentState state = SegmentState::Active;
    uint32_t pages_active = 0;
    uint32_t pages_cold = 0;
    uint32_t pages_spilling = 0;
    uint32_t pages_free = 0;
    uint32_t pages_expired = 0;  // Part of pages_cold.
    std::vector<int32_t> free_list;
  };

  uint32_t SegmentIndex(int32_t page_id) const noexcept {
    return static_cast<uint32_t>(page_id) / pages_per_segment_;
  }

  SegmentDesc& SegmentForPage(int32_t page_id) noexcept {
    return segments_[SegmentIndex(page_id)];
  }

  uint32_t AppendSegmentInternal(bool count_as_expand) {
    const uint32_t seg_id = static_cast<uint32_t>(segments_.size());
    const uint32_t base = seg_id * pages_per_segment_;
    pages_.resize(base + pages_per_segment_);
    SegmentDesc seg;
    seg.state = SegmentState::Active;
    seg.pages_free = pages_per_segment_;
    seg.free_list.reserve(pages_per_segment_);
    for (int32_t id = static_cast<int32_t>(base + pages_per_segment_) - 1; id >= static_cast<int32_t>(base); --id) {
      pages_[static_cast<size_t>(id)].state = PageState::Free;
      seg.free_list.push_back(id);
    }
    segments_.push_back(std::move(seg));
    counts_.total_pages += pages_per_segment_;
    counts_.free_pages += pages_per_segment_;
    if (count_as_expand) ++stats_.segment_expands;
    return seg_id;
  }

  void RecordShrinkEvictions(const ShrinkResult& res, ShrinkReason reason, double now_s) {
    if (reason == ShrinkReason::Pressure) stats_.pressure_shrink_evicted_pages += res.cold_pages_evicted;
    if (reason == ShrinkReason::Idle) stats_.idle_shrink_evicted_pages += res.cold_pages_evicted;
    constexpr double kLogIntervalSeconds = 30.0;
    if (now_s - last_shrink_log_s_ < kLogIntervalSeconds) return;
    last_shrink_log_s_ = now_s;
    const char* label = reason == ShrinkReason::Pressure ? "pressure" : reason == ShrinkReason::Idle ? "idle" : "manual";
    std::fprintf(stderr, "kv_pool: shrink evicted %u cold pages (~%llu tokens) from segment %u "
                         "(reason=%s, cold_remaining=%u, segments=%u)\n",
                 res.cold_pages_evicted, static_cast<unsigned long long>(res.cold_pages_evicted) * kKvPageTokens,
                 res.segment_id, label, counts_.cold_cached_pages, AllocatedSegments() - 1);
  }

  void EvictColdSubtree(uint32_t node_id, uint32_t retiring_seg_id, PoolClock clock, bool allow_spill_retiring) {
    if (node_id == kInvalidTreeNode || !nodes_[node_id].alive) return;
    // Post-order detach all cold children first so this node becomes a leaf.
    while (!nodes_[node_id].children.empty()) {
      const uint32_t child = nodes_[node_id].children.back();
      EvictColdSubtree(child, retiring_seg_id, clock, allow_spill_retiring);
    }
    TreeNode& node = nodes_[node_id];
    if (!node.alive) return;
    const int32_t page_id = node.page_id;
    PageDesc& page = pages_[static_cast<size_t>(page_id)];
    if (page.state != PageState::ColdCached) return;

    const bool is_protected = node.proven;
    RemoveFromEvictionList(node_id);
    const PageKey key = node.key;
    const auto evicted_ckpt = DetachColdLeafNode(node_id);
    page.tree_node = kInvalidTreeNode;
    page.partial_len = 0;
    ++stats_.cold_evictions;

    const bool in_retiring = (SegmentIndex(page_id) == retiring_seg_id);
    if (in_retiring && allow_spill_retiring) {
      SpillTicket ticket;
      const SpillDecision decision =
          spill_budget_.TryEnqueue(config_.page_bytes, clock.now_s, clock.day_id, clock.nvme_temp_c, ticket);
      if (decision == SpillDecision::Enqueue) {
        ClearColdAge(page_id);
        page.state = PageState::Spilling;
        --counts_.cold_cached_pages;
        ++counts_.spilling_pages;
        SegmentDesc& seg = SegmentForPage(page_id);
        --seg.pages_cold;
        ++seg.pages_spilling;
        spilling_.emplace(page_id, SpillingEntry{key, ticket});
        enqueued_spills_.push_back(EnqueuedSpillDesc{page_id, key, evicted_ckpt, is_protected});
        ++stats_.spills_enqueued;
        return;
      }
    }
    TransitionColdToFree(page_id);
  }

  int32_t PopLowestFreePage() noexcept {
    for (uint32_t s = 0; s < segments_.size(); ++s) {
      SegmentDesc& seg = segments_[s];
      if (seg.state != SegmentState::Active || seg.free_list.empty()) continue;
      const int32_t pid = seg.free_list.back();
      seg.free_list.pop_back();
      --seg.pages_free;
      return pid;
    }
    return kInvalidPageId;
  }

  int32_t AllocateOneFreePageOutsideRetiring(PoolClock clock) {
    while (AllocatableFreePages() == 0 && ColdLeafCount() > 0) {
      EvictOneColdLeaf(clock, /*allow_spill=*/false);
    }
    const int32_t dst_pid = PopLowestFreePage();
    if (dst_pid == kInvalidPageId) return kInvalidPageId;
    --counts_.free_pages;
    ++counts_.active_unique_pages;
    ++SegmentForPage(dst_pid).pages_active;
    return dst_pid;
  }

  void RelocateActivePage(int32_t src_pid, int32_t dst_pid, std::unordered_set<uint64_t>& remapped_set) {
    PageDesc& src = pages_[static_cast<size_t>(src_pid)];
    PageDesc& dst = pages_[static_cast<size_t>(dst_pid)];
    dst = src;
    if (dst.tree_node != kInvalidTreeNode) {
      nodes_[dst.tree_node].page_id = dst_pid;
    }
    for (auto& [seq_id, seq] : sequences_) {
      for (int32_t& pid : seq.page_ids) {
        if (pid == src_pid) {
          pid = dst_pid;
          seq.mapping_generation = ++mapping_nonce_;
          remapped_set.insert(seq_id);
        }
      }
    }
    src.state = PageState::Free;
    src.active_ref = 0;
    src.tree_node = kInvalidTreeNode;
    src.partial_len = 0;
    SegmentDesc& src_seg = SegmentForPage(src_pid);
    --src_seg.pages_active;
    ++src_seg.pages_free;
    src_seg.free_list.push_back(src_pid);
    --counts_.active_unique_pages;
    ++counts_.free_pages;
    ++stats_.page_relocations;
  }

  void PinTreeNodeActive(uint32_t node_id, bool promote) noexcept {
    TreeNode& node = nodes_[node_id];
    RemoveFromEvictionList(node_id);
    if (promote) PromoteNode(node_id);
    PageDesc& page = pages_[static_cast<size_t>(node.page_id)];
    if (page.state == PageState::ColdCached) {
      ClearColdAge(node.page_id);
      page.state = PageState::Active;
      --counts_.cold_cached_pages;
      ++counts_.active_unique_pages;
      SegmentDesc& seg = SegmentForPage(node.page_id);
      --seg.pages_cold;
      ++seg.pages_active;
    }
    ++page.active_ref;
  }

  uint32_t AllocTreeNodeSlot() {
    if (!free_node_slots_.empty()) {
      const uint32_t id = free_node_slots_.back();
      free_node_slots_.pop_back();
      nodes_[id] = TreeNode{};
      return id;
    }
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    nodes_.emplace_back();
    return id;
  }

  uint32_t AttachFullPageToTree(int32_t page_id, const StateTenant& tenant, uint32_t parent_node,
                                const BlockDigest& block_hash, const BlockDigest& img_digest,
                                std::span<const int32_t> block_tokens) {
    const uint32_t node_id = AllocTreeNodeSlot();
    TreeNode& node = nodes_[node_id];
    node.alive = true;
    node.proven = false;
    node.page_id = page_id;
    node.parent = parent_node;
    node.key = PageKey{tenant, block_hash, img_digest};
    std::copy(block_tokens.begin(), block_tokens.end(), node.tokens.begin());

    if (parent_node != kInvalidTreeNode) {
      RemoveFromEvictionList(parent_node);
      nodes_[parent_node].children.push_back(node_id);
    }
    hash_index_.emplace(node.key, node_id);
    PageDesc& page = pages_[static_cast<size_t>(page_id)];
    page.tree_node = node_id;
    page.partial_len = 0;
    return node_id;
  }

  // Canonicalizes a full 64-token page at `block_idx` into the prefix tree, deduplicating
  // against any identical existing node in O(1). Returns true if deduplicated and freed.
  bool CanonicalizeBlockAt(ActiveSequence& seq, size_t block_idx) {
    const size_t start = block_idx * kKvPageTokens;
    const auto block_tokens = std::span<const int32_t>(seq.tokens).subspan(start, kKvPageTokens);
    const BlockDigest parent_hash = seq.block_hashes.empty() ? BlockDigest{} : seq.block_hashes.back();
    const uint32_t parent_node =
        block_idx == 0 ? kInvalidTreeNode : pages_[static_cast<size_t>(seq.page_ids[block_idx - 1])].tree_node;
    const BlockDigest img_digest = ComputeBlockImageDigest(seq.images, start, kKvPageTokens);
    const StateTenant& owner = BlockTenant(seq.tenant, seq.chain, block_idx);
    const BlockDigest block_hash = ComputePrefixBlockHash(owner, parent_hash, block_tokens, img_digest);
    const PageKey key{owner, block_hash, img_digest};

    const int32_t local_page = seq.page_ids[block_idx];
    const auto it = hash_index_.find(key);
    if (it != hash_index_.end()) {
      const TreeNode& existing = nodes_[it->second];
      if (existing.alive && existing.parent == parent_node &&
          std::equal(existing.tokens.begin(), existing.tokens.end(), block_tokens.begin())) {
        PinTreeNodeActive(it->second, /*promote=*/true);
        seq.page_ids[block_idx] = existing.page_id;
        seq.mapping_generation = ++mapping_nonce_;
        seq.block_hashes.push_back(block_hash);
        ReleaseActivePage(local_page, /*keep_in_cache=*/false);
        ++stats_.deduplicated_pages;
        return true;
      }
    }

    AttachFullPageToTree(local_page, owner, parent_node, block_hash, img_digest, block_tokens);
    seq.block_hashes.push_back(block_hash);
    return false;
  }

  uint32_t CanonicalizeUpToTail(ActiveSequence& seq, bool& tail_deduplicated) {
    tail_deduplicated = false;
    const size_t full_blocks = seq.tokens.size() / kKvPageTokens;
    if (full_blocks == 0) return 0;
    const size_t tail_block = full_blocks - 1;
    uint32_t dedup_count = 0;
    while (seq.block_hashes.size() < full_blocks) {
      const size_t idx = seq.block_hashes.size();
      const bool d = CanonicalizeBlockAt(seq, idx);
      if (d) {
        ++dedup_count;
        if (idx == tail_block) tail_deduplicated = true;
      }
    }
    return dedup_count;
  }

  std::optional<GdpCheckpointMeta> DetachColdLeafNode(uint32_t node_id) {
    TreeNode& node = nodes_[node_id];
    const uint32_t parent_id = node.parent;
    std::optional<GdpCheckpointMeta> evicted_gdp = node.gdp_checkpoint;
    if (evicted_gdp.has_value()) {
      --gdp_checkpoint_count_;
      gdp_checkpoint_bytes_ =
          gdp_checkpoint_bytes_ >= evicted_gdp->bytes ? gdp_checkpoint_bytes_ - evicted_gdp->bytes : 0;
      evicted_gdp_checkpoints_.push_back(*evicted_gdp);
      ++stats_.gdp_checkpoints_evicted;
    }
    if (auto it = hash_index_.find(node.key); it != hash_index_.end() && it->second == node_id) {
      hash_index_.erase(it);
    }
    node.alive = false;
    node.gdp_checkpoint.reset();
    node.children.clear();
    free_node_slots_.push_back(node_id);

    if (parent_id != kInvalidTreeNode) {
      TreeNode& parent = nodes_[parent_id];
      auto it = std::find(parent.children.begin(), parent.children.end(), node_id);
      if (it != parent.children.end()) {
        *it = parent.children.back();
        parent.children.pop_back();
      }
      AddToEvictionListIfColdLeaf(parent_id);
    }
    return evicted_gdp;
  }

  // Each transition out of ColdCached calls this, so the next cold period starts at age 0.
  void ClearColdAge(int32_t page_id) noexcept {
    PageDesc& page = pages_[static_cast<size_t>(page_id)];
    page.cold_since_s = -1.0;
    if (!page.expired) return;
    page.expired = false;
    --expired_cold_pages_;
    --SegmentForPage(page_id).pages_expired;
  }

  // #297: a reload uses the whole prefix, so its ancestors must not expire before the new page. No ancestor is older
  // than its descendants, so the walk can stop at the first page without an age.
  void RestartColdAge(uint32_t node_id) noexcept {
    for (; node_id != kInvalidTreeNode; node_id = nodes_[node_id].parent) {
      const int32_t page_id = nodes_[node_id].page_id;
      if (pages_[static_cast<size_t>(page_id)].cold_since_s < 0.0) return;
      ClearColdAge(page_id);
    }
  }

  void TransitionColdToFree(int32_t page_id) noexcept {
    ClearColdAge(page_id);
    PageDesc& page = pages_[static_cast<size_t>(page_id)];
    page.state = PageState::Free;
    page.active_ref = 0;
    page.tree_node = kInvalidTreeNode;
    page.partial_len = 0;
    --counts_.cold_cached_pages;
    ++counts_.free_pages;
    SegmentDesc& seg = SegmentForPage(page_id);
    --seg.pages_cold;
    ++seg.pages_free;
    seg.free_list.push_back(page_id);
  }

  // Puts the partial tail tokens of seq into the fresh page and drops its reference to the old tail.
  void CopyPartialTail(ActiveSequence& seq, int32_t fresh_page) {
    const int32_t old_page = seq.page_ids.back();
    const PageDesc& src = pages_[static_cast<size_t>(old_page)];
    PageDesc& dst = pages_[static_cast<size_t>(fresh_page)];
    dst.partial_len = seq.partial_tokens;
    std::copy_n(src.partial_tokens.begin(), seq.partial_tokens, dst.partial_tokens.begin());
    seq.page_ids.back() = fresh_page;
    seq.mapping_generation = ++mapping_nonce_;
    ReleaseActivePage(old_page, /*keep_in_cache=*/true);
    ++stats_.cow_copies;
  }

  void ReleaseActivePage(int32_t page_id, bool keep_in_cache) {
    PageDesc& page = pages_[static_cast<size_t>(page_id)];
    if (page.active_ref == 0) return;
    --page.active_ref;
    if (page.active_ref > 0) return;

    SegmentDesc& seg = SegmentForPage(page_id);
    if (page.tree_node != kInvalidTreeNode) {
      if (keep_in_cache || !nodes_[page.tree_node].children.empty()) {
        page.state = PageState::ColdCached;
        --counts_.active_unique_pages;
        ++counts_.cold_cached_pages;
        --seg.pages_active;
        ++seg.pages_cold;
        AddToEvictionListIfColdLeaf(page.tree_node);
      } else {
        const uint32_t node_id = page.tree_node;
        RemoveFromEvictionList(node_id);
        DetachColdLeafNode(node_id);
        page.state = PageState::Free;
        page.tree_node = kInvalidTreeNode;
        page.partial_len = 0;
        --counts_.active_unique_pages;
        ++counts_.free_pages;
        --seg.pages_active;
        ++seg.pages_free;
        seg.free_list.push_back(page_id);
      }
    } else {
      page.state = PageState::Free;
      page.partial_len = 0;
      --counts_.active_unique_pages;
      ++counts_.free_pages;
      --seg.pages_active;
      ++seg.pages_free;
      seg.free_list.push_back(page_id);
    }
  }

  // Allocates `count` physical pages for an active sequence (lowest active segment first).
  // Urgent demand allocation evicts only the exact deficit directly from ColdCached to Free
  // (never draining unrelated cold pages into Spilling); async SSD spills run through explicit
  // background EvictOneColdLeaf(clock, true).
  std::vector<int32_t> AllocateUrgentPages(uint32_t count, PoolClock clock) {
    std::vector<int32_t> out;
    out.reserve(count);
    while (AllocatableFreePages() < count && ColdLeafCount() > 0) {
      EvictOneColdLeaf(clock, /*allow_spill=*/false);
    }
    if (AllocatableFreePages() < count) return out;
    for (uint32_t i = 0; i < count; ++i) {
      const int32_t pid = PopLowestFreePage();
      if (pid == kInvalidPageId) break;
      PageDesc& p = pages_[static_cast<size_t>(pid)];
      p.state = PageState::Active;
      p.active_ref = 1;
      p.tree_node = kInvalidTreeNode;
      p.partial_len = 0;
      --counts_.free_pages;
      ++counts_.active_unique_pages;
      ++SegmentForPage(pid).pages_active;
      out.push_back(pid);
    }
    return out;
  }

  KvPagePoolConfig config_{};
  SpillBudget spill_budget_;
  PoolCounts counts_{};
  PoolStats stats_{};
  double last_shrink_log_s_ = -std::numeric_limits<double>::infinity();
  double last_expire_scan_s_ = -std::numeric_limits<double>::infinity();
  uint32_t expired_cold_pages_ = 0;  // Part of counts_.cold_cached_pages.

  uint32_t pages_per_segment_ = 0;
  uint32_t min_segments_ = 1;
  uint32_t max_segments_ = 1;
  std::optional<uint32_t> retiring_seg_;
  std::vector<SegmentDesc> segments_;
  std::vector<PageDesc> pages_;
  std::unordered_map<int32_t, SpillingEntry> spilling_;
  std::vector<EnqueuedSpillDesc> enqueued_spills_;
  std::vector<uint32_t> write_through_nodes_;

  std::vector<TreeNode> nodes_;
  std::vector<uint32_t> free_node_slots_;
  std::unordered_map<PageKey, uint32_t, PageKeyHash> hash_index_;
  std::list<uint32_t> probation_leaves_;
  std::list<uint32_t> protected_leaves_;
  size_t gdp_checkpoint_count_ = 0;
  uint64_t gdp_checkpoint_bytes_ = 0;
  std::vector<GdpCheckpointMeta> evicted_gdp_checkpoints_;

  uint64_t mapping_nonce_ = 0;
  std::unordered_map<uint64_t, ActiveSequence> sequences_;
};

// Strict FIFO admission controller with starvation-free head-of-line reservation and
// deadlock-free LIFO preemption when active sequences collectively grow to 100% of pool capacity.
class FifoAdmissionController {
 public:
  explicit FifoAdmissionController(KvPagePool& pool) : pool_(pool) {}

  size_t QueueSize() const noexcept { return queue_.size(); }
  uint64_t CompletionEpoch() const noexcept { return completion_epoch_; }

  std::optional<uint64_t> FrontRequestId() const noexcept {
    return queue_.empty() ? std::nullopt : std::optional<uint64_t>(queue_.front().request.request_id);
  }

  bool IsQueued(uint64_t request_id) const noexcept { return queued_ids_.contains(request_id); }

  // Enqueues an incoming request in strict FIFO order and attempts immediate head-of-line admission.
  AdmitResult Submit(SequenceRequest request, PoolClock clock) {
    AdmitResult res;
    if (request.prompt_tokens.empty()) {
      res.status = AdmitStatus::RejectedEmpty;
      return res;
    }
    if (request.request_id == 0 || pool_.HasSequence(request.request_id) ||
        queued_ids_.contains(request.request_id)) {
      res.status = AdmitStatus::RejectedDuplicate;
      return res;
    }
    if (request.prompt_tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      res.status = AdmitStatus::RejectedExceedsPool;
      return res;
    }
    const size_t prompt_pages = KvPagePool::PagesForTokens(request.prompt_tokens.size());
    if (prompt_pages > pool_.MaxTotalPages()) {
      res.status = AdmitStatus::RejectedExceedsPool;
      return res;
    }

    const uint64_t id = request.request_id;
    const uint64_t order = ++next_arrival_order_;
    queued_ids_.insert(id);
    queue_.push_back(QueuedRequest{std::move(request), order, false, 0});

    // Only attempt admission if this request is at the FIFO head (strict head-of-line reservation).
    if (queue_.size() == 1) {
      if (TryAdmitSingleFront(clock, &res)) {
        return res;
      }
    }

    res.status = AdmitStatus::Queued;
    res.queue_position = queue_.size() - 1;
    return res;
  }

  // Admits waiting requests strictly from the front of the FIFO queue until the head cannot fit.
  std::vector<uint64_t> TryAdmitFront(PoolClock clock) {
    std::vector<uint64_t> admitted;
    while (!queue_.empty()) {
      AdmitResult single;
      if (!TryAdmitSingleFront(clock, &single)) break;
      admitted.push_back(last_admitted_id_);
    }
    return admitted;
  }

  // Grows an active sequence by `tokens`. When active sequences fill 100% of pool capacity with
  // zero evictable cold pages, preempts the newest active sequence (LIFO) back to the FIFO queue
  // in original arrival order to guarantee deadlock-free forward progress.
  GrowResult AppendTokens(uint64_t request_id, std::span<const int32_t> tokens, PoolClock clock,
                          bool canonicalize_completed = true) {
    if (!pool_.HasSequence(request_id)) {
      GrowResult res;
      res.status = GrowStatus::UnknownSequence;
      return res;
    }

    GrowResult res = pool_.AppendTokens(request_id, tokens, clock, canonicalize_completed);
    if (res.status == GrowStatus::Ok || res.status == GrowStatus::ExceedsPoolCapacity) {
      return res;
    }

    // Pool is at 100% active/spilling capacity with insufficient evictable cold pages.
    if (!pool_.PagesNeededToAppend(request_id, tokens.size()).has_value()) {
      res.status = GrowStatus::UnknownSequence;
      return res;
    }

    // Last-resort LIFO preemption only when multiple active sequences contend for 100% of the pool.
    std::vector<uint64_t> preempted;
    while (pool_.ActiveSequenceCount() > 1) {
      const auto newest = pool_.NewestActiveSequence(0);
      if (!newest.has_value()) break;

      if (*newest == request_id) {
        // The requester itself is the newest active sequence: preempt itself (LIFO) so older
        // active sequences never suffer priority inversion or livelock.
        PreemptActiveSequence(request_id);
        preempted.push_back(request_id);
        GrowResult out;
        out.status = GrowStatus::Preempted;
        out.preempted_request_ids = std::move(preempted);
        return out;
      }

      PreemptActiveSequence(*newest);
      preempted.push_back(*newest);

      // Recompute need after preemption: releasing a sibling can drop a CoW requirement to 0.
      const auto cur_need = pool_.PagesNeededToAppend(request_id, tokens.size());
      const PoolCounts counts = pool_.Counts();
      if (cur_need.has_value() &&
          uint64_t(pool_.AllocatableFreePages()) + uint64_t(counts.cold_cached_pages) >= uint64_t(*cur_need)) {
        GrowResult retry = pool_.AppendTokens(request_id, tokens, clock, canonicalize_completed);
        retry.preempted_request_ids = std::move(preempted);
        return retry;
      }
    }

    // Only one active sequence remains. Either it awaits in-flight SSD spills or exceeds total_pages.
    GrowResult final_try = pool_.AppendTokens(request_id, tokens, clock, canonicalize_completed);
    final_try.preempted_request_ids = std::move(preempted);
    return final_try;
  }

  // Zero-copy fork of an active sequence registered with the controller's arrival order.
  // Refuses forks while any request waits in the FIFO queue so forks cannot starve the FIFO head.
  bool ForkSequence(uint64_t src_request_id, uint64_t dst_request_id) {
    if (!queue_.empty()) return false;
    if (src_request_id == 0 || dst_request_id == 0 || pool_.HasSequence(dst_request_id) ||
        queued_ids_.contains(dst_request_id)) {
      return false;
    }
    const uint64_t order = ++next_arrival_order_;
    if (!pool_.ForkSequence(src_request_id, dst_request_id, order)) return false;
    arrival_orders_[dst_request_id] = order;
    if (const auto it = max_new_tokens_.find(src_request_id); it != max_new_tokens_.end()) {
      max_new_tokens_[dst_request_id] = it->second;
    }
    return true;
  }

  // Finishes an active sequence, advances the completion epoch, and admits ready FIFO heads.
  std::vector<uint64_t> CompleteSequence(uint64_t request_id, PoolClock clock) {
    if (!pool_.ReleaseSequence(request_id, /*keep_in_cache=*/true)) return {};
    max_new_tokens_.erase(request_id);
    arrival_orders_.erase(request_id);
    ++completion_epoch_;
    return TryAdmitFront(clock);
  }

  // Cancels a queued or active sequence, releases its pages, and admits ready FIFO heads.
  std::vector<uint64_t> CancelSequence(uint64_t request_id, PoolClock clock, bool keep_prefix = true) {
    if (queued_ids_.erase(request_id) > 0) {
      auto it = std::find_if(queue_.begin(), queue_.end(),
                             [request_id](const QueuedRequest& q) { return q.request.request_id == request_id; });
      if (it != queue_.end()) queue_.erase(it);
      return TryAdmitFront(clock);
    }
    if (!pool_.ReleaseSequence(request_id, keep_prefix)) return {};
    max_new_tokens_.erase(request_id);
    arrival_orders_.erase(request_id);
    ++completion_epoch_;
    return TryAdmitFront(clock);
  }

  // Completes an async SSD spill and immediately retries head-of-line FIFO admission.
  std::vector<uint64_t> CompleteSpill(int32_t page_id, bool succeeded, PoolClock clock) {
    if (!pool_.CompleteSpill(page_id, succeeded)) return {};
    return TryAdmitFront(clock);
  }

  // Verifies both KvPagePool invariants and FIFO controller invariants.
  void CheckInvariants() const {
    pool_.CheckInvariants();
    if (queue_.size() != queued_ids_.size()) {
      throw std::logic_error("FIFO queue size disagrees with queued_ids set");
    }
    uint64_t prev_order = 0;
    for (const auto& item : queue_) {
      if (!queued_ids_.contains(item.request.request_id)) {
        throw std::logic_error("queued request missing from queued_ids set");
      }
      if (pool_.HasSequence(item.request.request_id)) {
        throw std::logic_error("request is simultaneously active and queued");
      }
      if (item.arrival_order <= prev_order) {
        throw std::logic_error("FIFO queue is not strictly ordered by arrival_order");
      }
      prev_order = item.arrival_order;
    }
  }

 private:
  struct QueuedRequest {
    SequenceRequest request;
    uint64_t arrival_order = 0;
    bool preempted = false;
    uint64_t preempt_epoch = 0;
  };

  bool TryAdmitSingleFront(PoolClock clock, AdmitResult* out_result) {
    if (queue_.empty()) return false;
    const QueuedRequest& head = queue_.front();
    // Prevent immediate thrash re-admission of a preempted sequence until an active sequence completes.
    if (head.preempted && pool_.ActiveSequenceCount() > 0 && completion_epoch_ == head.preempt_epoch) {
      return false;
    }
    const PrefixPlan plan = pool_.PlanPrefix(head.request.tenant, head.request.prompt_tokens, head.request.images,
                                             std::numeric_limits<size_t>::max(), head.request.chain);
    if (!pool_.CanAdmitPlan(plan)) return false;

    const uint64_t id = head.request.request_id;
    const uint64_t order = head.arrival_order;
    const uint32_t max_new = head.request.max_new_tokens;
    const bool ok = pool_.OpenSequence(id, head.request.tenant, head.request.prompt_tokens, head.request.images, clock,
                                       order, out_result, std::numeric_limits<size_t>::max(),
                                       /*canonicalize_unmatched=*/true, head.request.chain);
    if (!ok) return false;

    queued_ids_.erase(id);
    queue_.pop_front();
    arrival_orders_[id] = order;
    max_new_tokens_[id] = max_new;
    last_admitted_id_ = id;
    return true;
  }

  void PreemptActiveSequence(uint64_t victim_id) {
    const uint32_t max_new = max_new_tokens_.contains(victim_id) ? max_new_tokens_[victim_id] : 0;
    auto snap = pool_.SnapshotSequenceRequest(victim_id, max_new);
    const uint64_t order = arrival_orders_.contains(victim_id) ? arrival_orders_[victim_id] : ++next_arrival_order_;
    pool_.ReleaseSequence(victim_id, /*keep_in_cache=*/true);
    pool_.RecordPreemption();
    max_new_tokens_.erase(victim_id);
    arrival_orders_.erase(victim_id);

    if (!snap.has_value()) return;
    QueuedRequest requeued{std::move(*snap), order, true, completion_epoch_};
    queued_ids_.insert(victim_id);
    auto pos = std::lower_bound(queue_.begin(), queue_.end(), order,
                                [](const QueuedRequest& q, uint64_t ord) { return q.arrival_order < ord; });
    queue_.insert(pos, std::move(requeued));
  }

  KvPagePool& pool_;
  std::deque<QueuedRequest> queue_;
  std::unordered_set<uint64_t> queued_ids_;
  std::unordered_map<uint64_t, uint64_t> arrival_orders_;
  std::unordered_map<uint64_t, uint32_t> max_new_tokens_;
  uint64_t next_arrival_order_ = 0;
  uint64_t completion_epoch_ = 0;
  uint64_t last_admitted_id_ = 0;
};

}  // namespace crucible

#undef KV_POOL_HD
