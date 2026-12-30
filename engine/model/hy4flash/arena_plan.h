// UMA accounting: a shared buffer counts once. Slots retain fixed
// page tables across segment changes and graph replay, even for short contexts.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

#include "kv_pool_layout.h"
#include "prefill_policy.h"

namespace crucible::hy4flash {

// Verified tensor payloads in HY4_FLASH_DESIGN.md. For other K mixes, pass the
// byte counts from ValidateWeights instead of inferring them from average bpw.
inline constexpr uint64_t kXylolabsTextBytes = 81284273648ull, kHonkwareTextBytes = 81909880304ull;
inline constexpr uint64_t kPackedVisionBytes = 422755464, kExl3DraftBytes = 506159694, kBf16DraftBytes = 1704230480;
inline constexpr uint64_t kEngramCacheBudget = 256u << 20;
inline constexpr int kHy4PageTableEntries = kMaxContext / kHy4FlashKvPageTokens + 1;

struct Hy4SlotLayout {
  size_t swa = 0, tails = kSwaRingBytes, indices = 0, draft_kv = 0, page_ids = 0, bytes = 0;
};

constexpr Hy4SlotLayout PlanHy4Slot(bool draft) {
  Hy4SlotLayout s;
  s.indices = s.tails + kGroupTailBytes;
  s.draft_kv = s.indices + (draft ? Hy4Align256(kDraftIndexBytes) : 0);
  s.page_ids = s.draft_kv + (draft ? Hy4Align256(kDraftKvBytes) : 0);
  s.bytes = s.page_ids + Hy4Align256(kHy4PageTableEntries * sizeof(int32_t));
  return s;
}
static_assert(PlanHy4Slot(true).bytes == 17860352);

// The permanent draft state is the last committed selection and hidden vector.
// Draft KV, verifier logs and page bindings are scratch, not part of a turn.
constexpr size_t Hy4TurnCheckpointBytes(bool draft) {
  return Hy4FlashPagedKvGeometry::checkpoint_bytes + sizeof(Hy4RotaryState) +
         (draft ? kDraftIndexBytes + kHidden * sizeof(float) : 0);
}
// HostCheckpointStore keeps at least four entries. A capture allocates its payload before the store evicts one.
constexpr uint64_t Hy4CheckpointPeakBytes(uint64_t cache_bytes, bool draft) {
  const uint64_t payload = Hy4TurnCheckpointBytes(draft);
  return std::max(cache_bytes, 4 * payload) + payload;
}
static_assert(Hy4CheckpointPeakBytes(0, true) == 88832120);

namespace arena_detail {
// All matrix dimensions below are bounded by the validated model geometry.
// Avoid 4 KiB strides in the LPDDR5X bank-conflict range. Allocate each phase
// from a copy of the persistent cursor and retain only its high-water mark.
struct Cursor {
  uint64_t end = 0;
  constexpr Hy4Region Matrix(uint64_t rows, uint64_t cols, uint64_t element_bytes = sizeof(float)) {
    uint64_t stride = cols * element_bytes;
    if (stride >= 4096 && stride < (4u << 20) && stride % 4096 == 0) stride += 256;
    const Hy4Region region{end, rows * stride, stride};
    end += Hy4Align256(region.bytes);
    return region;
  }
};

constexpr void Attention(Hy4WorkspaceLayout& w, Cursor c) {
  const int rows = w.rows;
  w.query = c.Matrix(rows, kHeadsSwa * kQkHead);
  w.q_latent = c.Matrix(rows, kQLora);
  w.kv = c.Matrix(rows, kKvLora + kRope);
  w.gate = c.Matrix(rows, kHeadsSwa * kVHead);
  w.absorbed = c.Matrix(rows, kHeadsSwa * kKvLora);
  w.attention = c.Matrix(rows, kHeadsSwa * kVHead);
  // Split decode runs in strips of at most eight rows. Expand at most eight
  // heads and 2048 keys at a time, including the previous SWA window.
  w.split_partials = c.Matrix(kVerifyRows * kHeadsSwa * 16, kKvLora + 2);
  w.expanded = c.Matrix(8 * kIdxTokens, kNope + kVHead, sizeof(uint16_t));
  w.index_q = c.Matrix(rows, kIdxHeads * kIdxDim);
  w.index_keys = c.Matrix(rows + kMaxBatchSlots * (kIdxGroup - 1), kIdxDim);
  // Long decode stores up to eight full score vectors. Streaming prefill
  // instead retains two (score, ID) buffers and four metadata words per row.
  w.index_groups = c.Matrix(rows, kIdxTopK + 1, sizeof(int32_t));
  auto decode = c;
  w.index_decode_scores = decode.Matrix(kVerifyRows, kMaxContext / kIdxGroup);
  // 11+11+10 bit histograms, three padded split counters, eight control
  // words and one candidate ID per split per retained group.
  constexpr size_t state_words = 2048 + 2048 + 1024 + 3 * 64 + 8;
  w.index_radix = decode.Matrix(kVerifyRows, state_words + kHy4IndexSplits * kIdxTopK, sizeof(uint32_t));
  const int panel = std::min(rows, 512);
  w.index_scores = c.Matrix(panel, kHy4IndexWindow);
  w.index_merge = c.Matrix(panel, 4 * kIdxTopK + 4, sizeof(uint32_t));
  c.end = std::max(c.end, decode.end);
  w.total_bytes = std::max(w.total_bytes, c.end);
}

constexpr void Moe(Hy4WorkspaceLayout& w, Cursor c) {
  const int routes = w.rows * kTopK;
  w.moe_packed = c.Matrix(routes, kLatentMoe, sizeof(uint16_t));
  w.router_scores = c.Matrix(w.rows, kExperts);
  w.route_ids = c.Matrix(w.rows, kTopK, sizeof(int32_t));
  w.route_weights = c.Matrix(w.rows, kTopK);
  w.route_groups = c.Matrix(routes + kExperts, 4, sizeof(int32_t));
  w.moe_gate = c.Matrix(routes, kMoeInter);
  w.moe_up = c.Matrix(routes, kMoeInter);
  w.moe_down = c.Matrix(routes, kLatentMoe);
  w.latent = c.Matrix(w.rows, kLatentMoe);
  w.shared = c.Matrix(w.rows, kHidden);
  w.total_bytes = std::max(w.total_bytes, c.end);
}

constexpr void Vision(Hy4WorkspaceLayout& w) {
  // Vision finishes before text prefill. Preserve full-image feature rows for
  // bidirectional attention, but only one tile of the MLP and merger.
  Cursor c;
  w.vision_pixels = c.Matrix(3 * kVitGrid * kVitPatch, kVitGrid * kVitPatch, sizeof(uint16_t));
  w.vision_hidden = c.Matrix(kVitGrid * kVitGrid, kVitDim);
  w.vision_qkv = c.Matrix(3 * kVitGrid * kVitGrid, kVitDim);
  w.vision_tile = c.Matrix(kVisionTileRows, kVitInterPad);
  w.vision_merge = c.Matrix(kVisionTileRows, 4 * kVitDim);
  w.vision_linear_in = c.Matrix(kVisionTileRows, kVitInterPad, sizeof(uint16_t));
  w.vision_partial = c.Matrix(kVisionTileRows, kVitInterPad);
  w.vision = {0, c.end, 0};
  // Merged image rows outlive the encoder and can span multiple text chunks.
  c.end = std::max(w.total_bytes, c.end);
  w.vision_embeddings = c.Matrix((kVitGrid / 2) * (kVitGrid / 2 + 1), kHidden);
  w.total_bytes = c.end;
}

constexpr Hy4WorkspaceLayout Workspace(int rows, int slots, bool draft, bool vision) {
  Hy4WorkspaceLayout w;
  w.output_rows = slots * kVerifyRows;
  w.rows = std::max(rows, w.output_rows);
  Cursor c;
  w.streams = c.Matrix(w.rows, kHidden * kHcMult);
  w.normalized = c.Matrix(w.rows, kHidden);
  w.branch = c.Matrix(w.rows, kHidden);
  w.post = c.Matrix(w.rows, kHcMult);
  w.linear_in = c.Matrix(w.rows, kHeadsSwa * kVHead, sizeof(uint16_t));
  // The head and other projections reuse the same partial buffer. Size for
  // the larger operation, including when the prompt capacity is tiny.
  auto head = c;
  w.head_partial = head.Matrix(w.output_rows, kVocab);
  w.linear_partial = c.Matrix(w.rows, kHeadsSwa * kVHead);
  c.end = std::max(c.end, head.end);
  w.logits = c.Matrix(w.output_rows, kVocab);
  if (draft) {
    w.verify_groups = c.Matrix(slots * kDflyLayers * kVerifyRows, kGroups, sizeof(int32_t));
    w.draft_hidden = c.Matrix(slots * kDflyMaxDraft, kHidden);
    w.draft_low = c.Matrix(slots * kDflyMaxDraft, kDflyLcRank);
  }
  Attention(w, c);
  Moe(w, c);
  auto dense = c;
  w.dense_gate = dense.Matrix(w.rows, kDenseInter);
  w.dense_up = dense.Matrix(w.rows, kDenseInter);
  auto eng = c;
  w.engram_input = eng.Matrix(w.rows, kEngramDim);
  w.engram_keys = eng.Matrix(w.rows, kHidden * kHcMult);
  w.engram_value = eng.Matrix(w.rows, kHidden);
  if (draft) w.draft_mlp = c.Matrix(2 * slots * kDflyMaxDraft, kDflyInter);
  w.total_bytes = std::max({w.total_bytes, dense.end, eng.end, c.end});
  if (vision) Vision(w);
  // These slot values survive all phases, including image encoding for a new turn.
  Cursor persistent{w.total_bytes};
  if (draft) w.accepted_hidden = persistent.Matrix(slots, kHidden);
  w.rotary = persistent.Matrix(slots, 1, sizeof(Hy4RotaryState));
  w.total_bytes = persistent.end;
  return w;
}
}  // namespace arena_detail

inline constexpr int kMaxPoolTokens = kHy4FlashKvMaxSegments * kHy4FlashKvMaxPagesPerSeg * kHy4FlashKvPageTokens;

struct Hy4ArenaRequest {
  int slots = 1, context_tokens = kMaxContext, prefill_rows = kMaxPrefillRows;
  // Price one full context at startup unless the caller sets a separate pool budget.
  int pooled_tokens = 0;
  uint32_t min_segments = 0;
  uint32_t pages_per_segment = kHy4FlashKvDefaultPagesPerSegment;
  Hy4KvTier kv_tier = Hy4KvTier::kBf16;
  std::optional<bool> compact_index;
  bool exact_mode = false, head_screen = true;
  int head_k = 6;
  uint64_t text_bytes = kHonkwareTextBytes, vision_bytes = kPackedVisionBytes, draft_bytes = kExl3DraftBytes;
  uint64_t budget_bytes = 128ull << 30, reserve_bytes = 6ull << 30, cache_bytes = kEngramCacheBudget;
};

struct Hy4ArenaPlan {
  Hy4FlashPagedKvGeometry geometry;
  Hy4SlotLayout slot;
  Hy4WorkspaceLayout workspace;
  uint64_t segments = 0, slab_bytes = 0, segment_bytes = 0, table_bytes = 0;
  uint32_t max_segments = 0;
  uint64_t overflow_bytes = 0, page_staging_bytes = 0, slot_bytes = 0, rollback_bytes = 0;
  uint64_t weights_bytes = 0, resident_bytes = 0, screen_bytes = 0, engram_gpu_bytes = 0;
  uint64_t cache_bytes = 0, staging_bytes = 0, uma_bytes = 0;
  std::string_view refusal;
  constexpr bool fits() const { return refusal.empty(); }
};

constexpr Hy4ArenaPlan PlanArena(const Hy4ArenaRequest& r) {
  Hy4ArenaPlan p;
  const auto refuse = [&](std::string_view why) { p.refusal = why; return p; };
  if (r.slots < 1 || r.slots > kMaxBatchSlots || r.context_tokens < 1 || r.context_tokens > kMaxContext ||
      r.prefill_rows < 1 || r.prefill_rows > kMaxPrefillRows || r.pooled_tokens < 0 ||
      r.pooled_tokens > kMaxPoolTokens) return refuse("invalid slot, context or pass size");
  if (!Hy4ValidTier(r.kv_tier) || !IsValidHy4FlashPagesPerSegment(r.pages_per_segment))
    return refuse("invalid KV tier or segment size");
  if (!r.text_bytes || r.head_k < kMinExl3K || r.head_k > kMaxExl3K || r.cache_bytes > kEngramCacheBudget)
    return refuse("invalid weight or cache configuration");
  p.geometry = r.exact_mode ? ComputeHy4FlashPagedKvGeometry() : ComputeHy4FlashPagedKvGeometry(r.kv_tier, r.compact_index);
  const auto pages = [](int tokens) { return (tokens + kHy4FlashKvPageMask) >> kHy4FlashKvPageShift; };
  const auto count = pages(r.pooled_tokens ? r.pooled_tokens : r.context_tokens);
  p.segments = (count + r.pages_per_segment - 1) / r.pages_per_segment;
  if (!r.pooled_tokens) p.segments = std::max<uint64_t>(p.segments, r.min_segments);
  if (r.min_segments > p.segments) return refuse("--kv-min-segments exceeds the resident KV pool");
  if (p.segments > kHy4FlashKvMaxSegments) return refuse("KV pool exceeds 256 addressable segments");
  // Growth above the startup charge requires a fresh memory check for every segment.
  p.max_segments = r.pooled_tokens ? uint32_t(p.segments) : kHy4FlashKvMaxSegments;
  p.segment_bytes = p.geometry.SegmentAllocBytes(r.pages_per_segment);
  p.slab_bytes = p.segments * p.segment_bytes;
  p.table_bytes = sizeof(Hy4FlashKvSegTables);
  p.overflow_bytes = p.geometry.SegmentAllocBytes(r.slots);
  p.page_staging_bytes = p.geometry.page_payload_bytes;
  p.slot = PlanHy4Slot(r.draft_bytes != 0);
  p.slot_bytes = p.slot.bytes;
  p.rollback_bytes = r.draft_bytes ? sizeof(Hy4VerifyRollbackSpec) : 0;
  p.workspace = arena_detail::Workspace(r.prefill_rows, r.slots, r.draft_bytes != 0, r.vision_bytes != 0);
  // A full batched verify can be larger than a small prompt chunk.
  p.staging_bytes = kEngramLayerCount * p.workspace.rows * kEngramDim * sizeof(float);
  p.cache_bytes = r.cache_bytes;
  if (r.head_screen && !r.exact_mode && HeadScreenSupportsLinear(kHidden, kVocab, r.head_k, 1))
    p.screen_bytes = HeadScreenTotalBytes(kHidden, kVocab);

  // Only file sizes and reserve are unbounded. All products above fit even at
  // 16 slots, 256 segments of 1024 pages and 4096 prefill rows.
  const auto add = [](uint64_t& dst, uint64_t bytes) {
    if (bytes > std::numeric_limits<uint64_t>::max() - dst) return false;
    dst += bytes;
    return true;
  };
  p.weights_bytes = r.text_bytes;
  p.resident_bytes = p.slab_bytes + p.table_bytes + p.overflow_bytes + p.page_staging_bytes +
                     r.slots * (p.slot_bytes + p.rollback_bytes);
  p.uma_bytes = p.cache_bytes + p.staging_bytes + p.screen_bytes + p.workspace.total_bytes;
  if (!add(p.weights_bytes, r.vision_bytes) || !add(p.weights_bytes, r.draft_bytes) ||
      !add(p.resident_bytes, p.weights_bytes) || !add(p.uma_bytes, p.resident_bytes) ||
      !add(p.uma_bytes, r.reserve_bytes)) return refuse("UMA byte count overflow");
  if (p.uma_bytes > r.budget_bytes) return refuse("UMA budget exceeded: reduce the context or the resident KV pool");
  return p;
}

}  // namespace crucible::hy4flash
