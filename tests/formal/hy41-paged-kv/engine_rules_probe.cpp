// Platform-rules probe for Hy4.1-flash paged KV formal verification.
// Checks every layout, encoding, hash, image-safety, and budget rule assumed by hy41PagedKv.qnt
// directly against the real C++ headers. CPU-only, ASan+UBSan clean.
#include "../../../engine/ffi/hy4flash_paged_kv.h"
#include "../../../engine/model/hy4flash/arena_plan.h"
#include "../../../engine/model/hy4flash/kv_pool_layout.h"
#include "../../../engine/runtime/kv_page_pool_types.h"
#include "../../../engine/runtime/prefill_checkpoints.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

namespace {
namespace hy = crucible::hy4flash;
namespace hf = crucible::ffi::hy4flash;
using crucible::BlockDigest;
using crucible::ComputeBlockImageDigest;
using crucible::ComputePrefixBlockHash;
using crucible::EphemeralBypassTenant;
using crucible::ImageSpanDesc;
using crucible::kKvPageTokens;
using crucible::kLocalTenant;
using crucible::StateTenant;

#define PROBE_CHECK(cond)                                                                          \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "PROBE FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

void ProbeGpuPageIdEncoding() {
  static_assert(kKvPageTokens == 64);
  static_assert(hy::kHy4FlashKvSegShift == 10);
  static_assert(hy::kHy4FlashKvMaxSegments == 256);
  static_assert(hy::kHy4FlashKvOverflowSeg == 256);

  for (uint32_t pps : {1u, 2u, 4u, 8u, 16u, 64u, 256u, 1024u}) {
    PROBE_CHECK(hy::IsValidHy4FlashPagesPerSegment(pps));
    std::set<int32_t> seen;
    for (uint32_t seg = 0; seg < 4; ++seg) {
      for (uint32_t local = 0; local < pps; ++local) {
        const int32_t pid = int32_t(seg * pps + local);
        const int32_t gpu = hy::EncodeHy4FlashGpuPageId(pid, pps);
        PROBE_CHECK(gpu == int32_t(seg * 1024u + local));
        PROBE_CHECK(hy::Hy4FlashGpuSegment(uint32_t(gpu)) == seg);
        PROBE_CHECK(hy::Hy4FlashLocalPage(uint32_t(gpu)) == local);
        PROBE_CHECK(seen.insert(gpu).second);
      }
    }
    for (int slot = 0; slot < hy::kMaxBatchSlots; ++slot) {
      const int32_t ov = hy::Hy4FlashOverflowGpuPageId(slot);
      PROBE_CHECK(ov == int32_t(256u * 1024u + uint32_t(slot)));
      PROBE_CHECK(!seen.contains(ov));
    }
  }
  PROBE_CHECK(!hy::IsValidHy4FlashPagesPerSegment(0));
  PROBE_CHECK(!hy::IsValidHy4FlashPagesPerSegment(3));
  PROBE_CHECK(hy::EncodeHy4FlashGpuPageId(-1, 4) == -1);
  PROBE_CHECK(hy::EncodeHy4FlashGpuPageId(256 * 4, 4) == -1);
  PROBE_CHECK(hy::Hy4FlashOverflowGpuPageId(-1) == -1);
  PROBE_CHECK(hy::Hy4FlashOverflowGpuPageId(hy::kMaxBatchSlots) == -1);
}

void ProbeGeometryAndPartialTail() {
  for (auto tier : {hy::Hy4KvTier::kBf16, hy::Hy4KvTier::kFp8Latent, hy::Hy4KvTier::kQ8Latent}) {
    for (bool compact : {false, true}) {
      const auto g = hy::ComputeHy4FlashPagedKvGeometry(tier, compact);
      PROBE_CHECK(g.num_sources == 12);
      PROBE_CHECK(g.PartialTailBytes(0) == 0);
      PROBE_CHECK(g.PartialTailBytes(64) == 0);
      size_t prev = 0;
      for (int rem = 1; rem < 64; ++rem) {
        const size_t sz = g.PartialTailBytes(rem);
        PROBE_CHECK(sz > prev && sz < g.page_payload_bytes);
        prev = sz;
      }
      // Segment plane layout is strictly non-overlapping and 256-byte aligned.
      const size_t seg_bytes = g.SegmentAllocBytes(4);
      const size_t pitch = seg_bytes / g.num_sources;
      for (int s = 0; s < g.num_sources; ++s) {
        const size_t kv_off = g.SegmentKvOffset(s, 4);
        const size_t idx_off = g.SegmentIndexOffset(s, 4);
        PROBE_CHECK((kv_off % 256) == 0 && (idx_off % 256) == 0);
        PROBE_CHECK(kv_off + 4 * g.KvPageBytes() <= idx_off);
        PROBE_CHECK(idx_off + 4 * g.IndexPageBytes() <= size_t(s + 1) * pitch);
      }
    }
  }
}

void ProbeTenantAndImageIsolationRules() {
  std::vector<int> tokens(64, 7);
  const std::array<ImageSpanDesc, 1> img_a{{{60, 66, 64, 64, {1}}}};
  const std::array<ImageSpanDesc, 1> img_b{{{60, 66, 64, 64, {2}}}};
  const BlockDigest d_none = ComputeBlockImageDigest({}, 0, 64);
  const BlockDigest d_a0 = ComputeBlockImageDigest(img_a, 0, 64);
  const BlockDigest d_b0 = ComputeBlockImageDigest(img_b, 0, 64);
  const BlockDigest d_a1 = ComputeBlockImageDigest(img_a, 64, 2);
  const BlockDigest d_a2 = ComputeBlockImageDigest(img_a, 66, 62);
  PROBE_CHECK(d_none == BlockDigest{});
  PROBE_CHECK(d_a0 != d_none && d_a0 != d_b0);
  PROBE_CHECK(d_a1 != d_none);
  PROBE_CHECK(d_a2 == d_none);

  StateTenant t1 = kLocalTenant;
  StateTenant t2 = kLocalTenant;
  t2[0] ^= 1;
  const BlockDigest h1 = ComputePrefixBlockHash(t1, {}, tokens, d_a0);
  const BlockDigest h2 = ComputePrefixBlockHash(t2, {}, tokens, d_a0);
  const BlockDigest h3 = ComputePrefixBlockHash(t1, {}, tokens, d_b0);
  PROBE_CHECK(h1 != h2 && h1 != h3 && h2 != h3);

  const StateTenant b1 = EphemeralBypassTenant(hf::Hy4FlashPagedKvPolicy::kBypassTag, 1);
  const StateTenant b2 = EphemeralBypassTenant(hf::Hy4FlashPagedKvPolicy::kBypassTag, 2);
  PROBE_CHECK(b1 != b2 && b1 != t1);

  // AlignSafeCheckpointPos agrees with Prefix::Safe for [60, 66): 64 snaps out (0), 128 stays 128.
  PROBE_CHECK(crucible::AlignSafeCheckpointPos(64, 64, 128, img_a, 128, 0) == 0);
  PROBE_CHECK(crucible::AlignSafeCheckpointPos(128, 64, 128, img_a, 128, 0) == 128);
}

// The model takes the bytes of a payload from Hy4TurnCheckpointBytes. The host plan reserves Hy4CheckpointPeakBytes for the store.
void ProbeCheckpointBytes() {
  static_assert(sizeof(hf::Hy4FlashTailCheckpoint) == 264);  // TAIL_ENTRY_BYTES on the replay host
  static_assert(hy::Hy4TurnCheckpointBytes(false) == 17713176);  // GRID_BYTES of the model and of replay.py
  static_assert(hy::Hy4TurnCheckpointBytes(true) > hy::Hy4TurnCheckpointBytes(false));
  for (const bool draft : {false, true}) {
    const uint64_t payload = hy::Hy4TurnCheckpointBytes(draft);
    // The largest charge of a tail (hy4flash_paged_kv.h:464-467), without the payload in it.
    const auto g = hy::ComputeHy4FlashPagedKvGeometry();
    const uint64_t tail_rows = sizeof(hf::Hy4FlashTailCheckpoint) + g.PartialTailBytes(63) + 63 * sizeof(int);
    PROBE_CHECK(2 * (payload + tail_rows) <= 4 * payload);  // the floor of two tails is inside the floor of four payloads
    for (const uint64_t cache : {uint64_t(0), 4 * payload - 1, 4 * payload, 4 * payload + 1, uint64_t(1) << 30}) {
      // A full store and the payload that waits for its place (host_checkpoint_store.h:152). A tail can go over this by the
      // rows of its partial page, less than 1 MiB.
      const uint64_t stored = std::max(cache, 4 * payload);
      PROBE_CHECK(hy::Hy4CheckpointPeakBytes(cache, draft) == stored + payload);
      PROBE_CHECK(tail_rows < (uint64_t(1) << 20));
    }
  }
}

}  // namespace

int main() {
  ProbeGpuPageIdEncoding();
  ProbeGeometryAndPartialTail();
  ProbeTenantAndImageIsolationRules();
  ProbeCheckpointBytes();
  std::puts("hy41-paged-kv engine rules probe: all checks passed");
  return 0;
}
