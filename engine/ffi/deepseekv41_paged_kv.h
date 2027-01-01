// DeepSeek-V4.1 policy for the shared paged KV pool: turn checkpoint capture, DSpark window rules and prefix matching.
// Admission, growth, pause, spill and telemetry are in runtime/paged_kv_coordinator.h.
// Pure host (zero HIP dependency): drives both CPU tests and libcrucible_deepseekv41.so GPU sessions.
//
// Pages hold the compressed latent rows and indexer key rows of every KV source layer. A prefix hit shares
// the full ancestor pages with zero copies and restores the O(1) turn checkpoint (window rings, DSpark
// window, partial compressor groups, Engram rolling tail) attached to the matched page.
#pragma once

#include "../model/deepseekv41/config.h"
#include "../model/deepseekv41/kv_pool_layout.h"
#include "../model/deepseekv41/vision_ref.h"
#include "../runtime/paged_kv_coordinator.h"
#include "../runtime/sha256.h"
#include "../runtime/tenant.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace crucible::ffi::deepseekv41 {

namespace dsv = crucible::deepseekv41;

// Device storage interface. Token arguments are page-relative token offsets; the storage converts them to
// compressed rows per source (token / ratio), which never straddle a page because every ratio divides 64.
struct Dsv41PagedStorage {
  virtual ~Dsv41PagedStorage() = default;
  virtual bool TryAllocateSegment(uint32_t seg_id) = 0;
  virtual void FreeSegment(uint32_t seg_id) = 0;
  virtual void Synchronize() = 0;
  virtual void BindSlotPages(int slot_idx, std::span<const int32_t> pool_pages) = 0;
  virtual void CopyPageRows(int32_t dst_pool_pid, int dst_token, int32_t src_pool_pid, int src_token, int tokens) = 0;
  virtual void CopyOverflowToPage(int slot_idx, int32_t dst_pool_pid, int tokens) = 0;
  virtual void ExtractKvPage(int32_t pool_pid, uint8_t* dst_host) = 0;
  virtual void RestoreKvPage(int32_t pool_pid, const uint8_t* src_host) = 0;
  virtual void ExtractTurnCheckpoint(int slot_idx, uint8_t* dst_host, bool decoder) = 0;
  virtual void RestoreTurnCheckpoint(int slot_idx, const uint8_t* src_host, bool decoder) = 0;
  virtual void TransferPartialTail(int slot_idx, int page_idx, int rem, uint8_t* host_buf, bool restore) = 0;
};

struct Dsv41PagedKvOptions {
  uint32_t pages_per_segment = dsv::kDsv41KvDefaultPagesPerSegment;
  uint32_t min_segments = dsv::kDsv41KvDefaultMinSegments;
  uint32_t initial_segments = dsv::kDsv41KvDefaultMinSegments;
  uint32_t max_segments = dsv::kDsv41KvDefaultMinSegments;
  uint32_t max_slots = 1;
  uint64_t reserve_bytes = uint64_t(8192) << 20;
  size_t cache_budget_bytes = 0;
  double idle_shrink_seconds = 45.0;
  double cold_max_idle_seconds = 0.0;
  bool mtp_enabled = true;
  // Row format of the device pages; must match the slab and the paged device states.
  dsv::KvPrecisionTier tier = dsv::KvPrecisionTier::kNativeFp4Fp8;
  std::string state_dir;
  int state_disk_gib = 64;
  int state_disk_write_gib_per_day = 300;
  int state_disk_max_temp_c = 0;
  int state_disk_write_delay_ms = 0;
  std::string spill_identity;
};

using Dsv41SessionTelemetryItem = KvSessionTelemetryItem;

struct Dsv41PagedOpenResult {
  bool admitted = false;
  size_t matched_tokens = 0;
  bool matched_mtp_valid = false;
  bool matched_decoder_valid = false;
  StateTenant effective_tenant{};
  std::vector<ImageSpanDesc> image_spans;
  std::string error;
};

// Before the fast decoder starts, only the encoder and global keys exist.
struct Dsv41CheckpointState {
  size_t tokens = 0;              // prompt or history length at the boundary
  size_t written_tokens = 0;      // tokens whose KV rows the device holds
  int pos = 0;                    // Dsv41DeviceState::pos
  int pending_decoder_begin = 0;  // first decoder token, or zero for a complete pass
  int mtp_pos = 0;                // DSpark window position
  bool decoder_window_valid = false;
  bool mtp_window_valid = false;
  int think_moe_top_k = 0;        // dynamic thinking routing changes hidden states
};

inline bool Dsv41CheckpointCoherent(const Dsv41CheckpointState& s) noexcept {
  if (s.pos <= 0 || size_t(s.pos) != s.tokens || s.written_tokens != s.tokens || s.think_moe_top_k != 0) return false;
  if (!s.decoder_window_valid) return s.pending_decoder_begin >= s.pos && !s.mtp_window_valid;
  return s.pending_decoder_begin == 0 && (!s.mtp_window_valid || s.mtp_pos == s.pos);
}

// Largest cached boundary that does not split an image span.
inline size_t ClampDsv41CachedTokens(size_t cached, std::span<const dsv::Dsv41ImageInput> images,
                                     const dsv::DeepseekV41VisionGeometry& vg) noexcept {
  if (cached == 0 || images.empty() || !vg.IsValid()) return cached;
  for (const auto& img : images) {
    const int n_tok = img.Tokens(vg);
    if (img.offset < 0 || n_tok <= 0) continue;
    const size_t start = size_t(img.offset);
    const size_t end = start + size_t(n_tok);
    if (start < cached && cached < end) return start;
  }
  return cached;
}

inline std::vector<ImageSpanDesc> ToDsv41ImageSpanDescs(std::span<const dsv::Dsv41ImageInput> imgs,
                                                        const dsv::DeepseekV41VisionGeometry& vg) {
  std::vector<ImageSpanDesc> out;
  out.reserve(imgs.size());
  for (const auto& img : imgs) {
    ImageSpanDesc d;
    d.offset = img.offset;
    d.end = img.End(vg);
    d.height = img.height;
    d.width = img.width;
    if (const auto parsed = ParseTenantHex(img.digest)) d.digest = *parsed;
    out.push_back(d);
  }
  return out;
}

// Folds the conversation policy (exact mode, Engram map generation, routing) into the page tenant so pages
// written under different numerics never collide.
inline StateTenant Dsv41PolicyTenant(const StateTenant& base, std::string_view policy_key) {
  if (policy_key.empty()) return base;
  static constexpr char kTag[] = "crucible-dsv41-kv-policy-v1";
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
  sha.Update(base.data(), base.size());
  sha.Update(reinterpret_cast<const uint8_t*>(policy_key.data()), policy_key.size());
  return sha.Digest();
}

// A private refresh can replace a keyed checkpoint even if the canonical
// pages have spilled. Only compare this key; it does not prove residency.
inline std::optional<PageKey> Dsv41PrivatePrefixKey(const StateTenant& tenant, std::span<const int> ids,
                                                     std::span<const ImageSpanDesc> images) {
  if (ids.size() < kKvPageTokens) return std::nullopt;
  BlockDigest parent{}, image{};
  for (size_t b = 0; b < ids.size() / kKvPageTokens; ++b) {
    const size_t start = b * kKvPageTokens;
    image = ComputeBlockImageDigest(images, start, kKvPageTokens);
    parent = ComputePrefixBlockHash(tenant, parent, ids.subspan(start, kKvPageTokens), image);
  }
  return PageKey{tenant, parent, image};
}

// Routed thinking (think_moe_top_k > 0) may cross </think> and change expert widths mid-decode, so
// decode blocks under routed thinking must never be canonicalized into the shared prefix tree.
inline bool Dsv41CanCanonicalizeDecode(std::string_view cache_control, int think_moe_top_k) noexcept {
  return cache_control != "bypass" && think_moe_top_k == 0;
}

inline size_t Dsv41CloseCanonicalizeBlocks(size_t pos, size_t prompt_len, int think_moe_top_k) noexcept {
  const size_t safe_tokens = think_moe_top_k > 0 ? std::min(pos, prompt_len) : pos;
  return safe_tokens / kKvPageTokens;
}

// Stages any images in [actual_matched, planned_restored) that were skipped during PeekMatchTokens.
// Throws on verification/I/O errors without touching GPU state so the caller can release cleanly.
inline void StageDsv41MissedImages(std::span<const dsv::Dsv41ImageInput> images,
                                   const dsv::DeepseekV41VisionGeometry& vg, size_t actual_matched,
                                   size_t planned_restored, std::vector<dsv::Dsv41StagedImage>& staged_images) {
  if (images.empty() || actual_matched >= planned_restored) return;
  if (staged_images.size() < images.size()) staged_images.resize(images.size());
  const auto need_encode = dsv::Dsv41ImagesToEncode(images, vg, actual_matched);
  size_t staged_bytes = 0;
  for (const auto& si : staged_images) staged_bytes += si.rgb.size();
  for (size_t idx : need_encode) {
    if (staged_images[idx].verified) continue;
    const size_t nbytes = images[idx].Bytes();
    const bool keep_rgb = (staged_bytes + nbytes <= dsv::kDsv41StagedRgbBudgetBytes);
    staged_images[idx] = dsv::VerifyAndStageDsv41Image(images[idx], keep_rgb);
    if (keep_rgb) staged_bytes += nbytes;
  }
}

// The turn checkpoint after a position inside a page, and the rows of that page.
struct Dsv41OffGridCheckpoint {
  StateTenant tenant{};
  std::optional<PageKey> last_full_key;
  size_t tokens = 0;
  // The pool chains complete pages at canonicalization. Keep only the unkeyed
  // suffix, or the exact IDs if a private page has no tree key yet.
  std::vector<int> suffix;
  std::vector<dsv::Dsv41CachedImageMeta> images;
  std::vector<uint8_t> ckpt_bytes;
  std::vector<uint8_t> tail_bytes;
  size_t charge = 0;
  CheckpointRecord record{};
  size_t TokenCount() const noexcept { return tokens; }
  std::span<const int> Suffix() const noexcept { return std::span(suffix).last(tokens % kKvPageTokens); }
};

class Dsv41PagedKvPolicy : public PagedStoragePolicy<Dsv41PagedStorage> {
 public:
  using PagedStoragePolicy::PagedStoragePolicy;
  using OffGridEntry = Dsv41OffGridCheckpoint;
  static constexpr std::string_view kBypassTag = "crucible-dsv41-bypass-v1";
  static constexpr std::string_view kFamilyLabel = "deepseekv41";
  static constexpr bool kBindOnGrowthOnly = true;

  void CopyRelocatedPage(int32_t dst, int32_t src, int rows) { storage_.CopyPageRows(dst, 0, src, 0, rows); }
  void CopyOverflowToPage(int slot, int32_t dst, int rows) { storage_.CopyOverflowToPage(slot, dst, rows); }
  // A shared partial tail would mean that the forward pass already wrote this sequence's rows into a page
  // that another reader holds. Partial tails are always private (only completed pages canonicalize, and an
  // off-grid restore copies the tail into a fresh page), so this is a broken invariant, not a copy to do.
  void OnDecodeCowCopy(const CowCopyDesc&) {
    throw std::logic_error("deepseekv41 paged kv: decode wrote rows into a shared tail page");
  }
};

class Dsv41PagedKvManager : public PagedKvCoordinator<Dsv41PagedKvPolicy> {
  using Coordinator = PagedKvCoordinator<Dsv41PagedKvPolicy>;
  using Images = std::span<const dsv::Dsv41ImageInput>;
  using OffGridIterator = CheckpointStore::OffGridIterator;
  // The trailer encodes bit 1 (decoder) and bit 0 (DSpark). A DSpark window requires a decoder.
  enum class Windows : uint8_t { Encoder = 0, Decoder = 2, Dspark = 3 };
  static constexpr size_t kCkptTrailerBytes = 4;

  // The longest checkpoint that a prompt can resume from: an off-grid entry, or else the grid payload grid_id.
  struct Match {
    size_t tokens = 0;
    std::optional<OffGridIterator> off_grid;
    uint64_t grid_id = 0;
  };

  // A prompt without its last token, which must run to produce logits, and the DSpark window that it needs.
  struct Lookup {
    const StateTenant& tenant;
    std::span<const int> ids;
    Images images;
    std::span<const ImageSpanDesc> spans;
    bool need_mtp;
    size_t sliding_window;
    size_t decoder_begin;

    // Same rule as Dsv41SnapshotEligible: a checkpoint without a valid DSpark window serves a DSpark request only when
    // the suffix prefill (>= 1 sliding window) rebuilds that window.
    bool WindowRequired(size_t n) const noexcept { return need_mtp && ids.size() + 1 - n < sliding_window; }
  };

 public:
  Dsv41PagedKvManager(const dsv::DeepseekV41Config& cfg, Dsv41PagedStorage& storage, Dsv41PagedKvOptions opts)
      : Dsv41PagedKvManager(cfg, dsv::ComputeDsv41PagedKvGeometry(cfg, opts.mtp_enabled, opts.tier), storage, opts) {}

  const dsv::Dsv41PagedKvGeometry& Geom() const noexcept { return geom_; }
  size_t StoredCheckpointBytes() const noexcept { return checkpoints_.GridEntryBytes(); }
  size_t CheckpointStoreSizeForTest() const noexcept { return checkpoints_.GridCount(); }
  size_t OffGridCheckpointCountForTest() const noexcept { return checkpoints_.OffGridCount(); }
  size_t HostCheckpointBytesForTest() const noexcept { return checkpoints_.TotalBytes(); }

  size_t PeekMatchTokens(const StateTenant& base_tenant, std::string_view policy_key, std::span<const int> ids,
                         Images imgs, bool need_mtp, std::string_view cache_control = "auto") {
    if (ids.size() <= 1 || !MayHit(cache_control)) return 0;
    const StateTenant tenant = Dsv41PolicyTenant(base_tenant, policy_key);
    const auto spans = ToDsv41ImageSpanDescs(imgs, cfg_.vision);
    return FindPagedMatch(MakeLookup(tenant, ids, imgs, spans, need_mtp, policy_key), /*allow_reload=*/false).tokens;
  }

  Dsv41PagedOpenResult OpenSequence(int slot_idx, uint64_t req_id, uint64_t seq_id, const StateTenant& base_tenant,
                                    std::string_view policy_key, std::span<const int> prompt_ids, Images imgs,
                                    bool need_mtp, std::string_view cache_control, bool allow_hit,
                                    PrefixUse use = PrefixUse::Prompt, size_t shared_prefix_tokens = 0) {
    Dsv41PagedOpenResult out;
    if (!BeginOpen(slot_idx, seq_id, out.error)) return out;
    out.effective_tenant = cache_control == "bypass" ? BypassTenant() : Dsv41PolicyTenant(base_tenant, policy_key);
    out.image_spans = ToDsv41ImageSpanDescs(imgs, cfg_.vision);
    Match match;
    if (allow_hit && MayHit(cache_control) && prompt_ids.size() > 1) {
      const Lookup lookup = MakeLookup(out.effective_tenant, prompt_ids, imgs, out.image_spans, need_mtp, policy_key);
      const auto matches_tail = [&](const PageKey& key, size_t blocks) {
        return std::ranges::any_of(checkpoints_.OffGrid(), [&](const OffGridEntry& c) {
          return c.tokens / kKvPageTokens == blocks && (!c.last_full_key || c.last_full_key == key) &&
                 CanResume(c, lookup);
        });
      };
      // A page above the last checkpoint that this request can resume from costs a read and a pool page for nothing.
      const auto usable = [&](const PageKey& key, size_t blocks) {
        return HasDiskCheckpoint(key, lookup, blocks * kKvPageTokens) || matches_tail(key, blocks);
      };
      ReloadSpilledPrefix(lookup.tenant, lookup.ids, lookup.spans, matches_tail, usable);
      match = FindPagedMatch(lookup, /*allow_reload=*/true, shared_prefix_tokens);
    }
    out.matched_tokens = match.tokens;
    Windows windows = Windows::Encoder;
    out.admitted = AdmitAndBind(slot_idx, req_id, seq_id, out.effective_tenant, prompt_ids, out.image_spans,
                                out.matched_tokens, out.error,
                                [&] { return RestoreCheckpoint(slot_idx, match, windows); }, use);
    if (!out.admitted) out.matched_tokens = 0;
    checkpoints_.MarkSharedGridPrefix(seq_id, shared_prefix_tokens, out.matched_tokens);
    out.matched_mtp_valid = out.matched_tokens > 0 && windows == Windows::Dspark;
    out.matched_decoder_valid = out.matched_tokens > 0 && windows != Windows::Encoder;
    return out;
  }

  // Captures an O(1) turn checkpoint at ids.size() tokens. Returns false when the state is not coherent
  // (invariant 3) or the boundary splits an image.
  bool CaptureCheckpoint(int slot_idx, uint64_t seq_id, const StateTenant& eff_tenant, std::span<const int> ids,
                         Images imgs, const Dsv41CheckpointState& state, bool refresh, size_t shared_prefix_tokens = 0) {
    if (ids.empty() || state.tokens != ids.size()) return false;
    Dsv41CheckpointState st = state;
    st.written_tokens = std::min(state.written_tokens, WrittenTokens(seq_id));
    if (!Dsv41CheckpointCoherent(st) || !IsImageSafe(ids.size(), imgs)) return false;
    const bool mtp = mtp_enabled_ && st.mtp_window_valid;
    const Windows windows = !st.decoder_window_valid ? Windows::Encoder : (mtp ? Windows::Dspark : Windows::Decoder);
    PruneOrphans();
    if (ids.size() % kKvPageTokens == 0) {
      const bool saved = CaptureGridCheckpoint(slot_idx, seq_id, ids.size() / kKvPageTokens - 1, windows, refresh);
      if (saved && ids.size() == shared_prefix_tokens) checkpoints_.MarkSharedGridPrefix(seq_id, ids.size(), ids.size());
      return saved;
    }
    CaptureOffGridCheckpoint(slot_idx, seq_id, eff_tenant, ids, imgs, windows, refresh, ids.size() == shared_prefix_tokens);
    return true;
  }

 private:
  Dsv41PagedKvManager(const dsv::DeepseekV41Config& cfg, const dsv::Dsv41PagedKvGeometry& geom,
                      Dsv41PagedStorage& storage, const Dsv41PagedKvOptions& opts)
      : Coordinator(Dsv41PagedKvPolicy(storage), Config(opts, geom), geom.checkpoint_bytes + kCkptTrailerBytes,
                    opts.cache_budget_bytes),
        cfg_(cfg),
        geom_(geom),
        device_(storage),
        mtp_enabled_(opts.mtp_enabled) {}

  static KvSegmentControllerConfig Config(const Dsv41PagedKvOptions& opts, const dsv::Dsv41PagedKvGeometry& geom) {
    constexpr PagedKvSegmentLimits kLimits{.default_pages_per_segment = dsv::kDsv41KvDefaultPagesPerSegment,
                                           .max_pages_per_segment = dsv::kDsv41KvMaxPagesPerSeg,
                                           .max_segments = dsv::kDsv41KvMaxSegments};
    auto config = MakePagedKvConfig(opts, geom, kLimits, "deepseekv41-v1");
    // Older binaries ignore the decoder bit. Keep these spills out of their namespace.
    config.spill_identity += "|window-trailer=1";
    config.checkpoint_mtp_valid = CheckpointMtpValid;
    config.checkpoint_decoder_valid = CheckpointDecoderValid;
    return config;
  }

  static bool MayHit(std::string_view cache_control) { return cache_control != "bypass" && cache_control != "refresh"; }
  Lookup MakeLookup(const StateTenant& tenant, std::span<const int> prompt_ids, Images imgs,
                    std::span<const ImageSpanDesc> spans, bool need_mtp, std::string_view policy_key) const {
    // An encoder-only hit requires the actual fast plan, not just a sufficiently long suffix.
    const auto plan = dsv::PlanDsv41Prefill(cfg_, int(prompt_ids.size()), policy_key != "fast", false);
    return {tenant, prompt_ids.first(prompt_ids.size() - 1), imgs, spans, need_mtp,
            size_t(std::max(1, cfg_.geom.sliding_window)), size_t(plan.begin)};
  }
  // No image spans the boundary at n tokens.
  bool IsImageSafe(size_t n, Images imgs) const { return ClampDsv41CachedTokens(n, imgs, cfg_.vision) == n; }

  static std::optional<Windows> ReadWindows(std::span<const uint8_t> bytes) noexcept {
    if (bytes.size() < kCkptTrailerBytes) return {};
    const auto t = bytes.last(kCkptTrailerBytes);
    // Legacy writers stored only complete decoder windows, with three zero padding bytes.
    if (!t[0] && !t[1] && !t[2] && t[3] <= 1) return t[3] ? Windows::Dspark : Windows::Decoder;
    if (t[0] != 'D' || t[1] != 'V' || t[2] != 1) return {};
    if (t[3] != 0 && t[3] != 2 && t[3] != 3) return {};
    return Windows(t[3]);
  }

  static bool CheckpointMtpValid(const std::vector<uint8_t>& bytes) noexcept {
    return ReadWindows(bytes) == Windows::Dspark;
  }

  static bool CheckpointDecoderValid(std::span<const uint8_t> bytes) noexcept {
    const auto windows = ReadWindows(bytes);
    return windows && *windows != Windows::Encoder;
  }

  bool HasDiskCheckpoint(const PageKey& key, const Lookup& lookup, size_t n) {
    return SpillStore()->HasGdpCheckpoint(key, lookup.WindowRequired(n), n > lookup.decoder_begin);
  }

  size_t PayloadBytes(Windows windows) const noexcept {
    return windows == Windows::Encoder ? geom_.encoder_checkpoint_bytes : geom_.checkpoint_bytes;
  }

  bool Eligible(const Lookup& lookup, std::span<const uint8_t> bytes, size_t n) const {
    const auto windows = ReadWindows(bytes);
    if (!windows || (*windows == Windows::Dspark && !mtp_enabled_)) return false;
    if (*windows == Windows::Encoder && n > lookup.decoder_begin) return false;
    return !lookup.WindowRequired(n) || *windows == Windows::Dspark;
  }

  static bool Replace(std::span<const uint8_t> bytes, Windows windows, bool refresh) {
    const auto prior = ReadWindows(bytes);
    if (!prior || *prior < windows) return true;
    return refresh && (windows != Windows::Encoder || *prior == windows);
  }

  // The caller checks the pages below the suffix of c.
  bool CanResume(const OffGridEntry& c, const Lookup& lookup) const {
    if (c.tokens > lookup.ids.size() || c.tenant != lookup.tenant) return false;
    if (!Eligible(lookup, c.ckpt_bytes, c.tokens)) return false;
    return std::ranges::equal(c.suffix, lookup.ids.first(c.tokens).last(c.suffix.size())) &&
           dsv::Dsv41ImagesPrefixMatch(c.images, lookup.images, cfg_.vision, c.tokens) &&
           IsImageSafe(c.tokens, lookup.images);
  }

  std::vector<uint8_t> ExtractCheckpoint(int slot_idx, Windows windows, bool grid) {
    // The shared grid store and disk reader require a fixed stride. Only the encoder payload crosses
    // the device boundary. Private off-grid entries need no padding.
    const size_t size = grid ? StoredCheckpointBytes() : PayloadBytes(windows) + kCkptTrailerBytes;
    std::vector<uint8_t> bytes(size, 0);
    device_.ExtractTurnCheckpoint(slot_idx, bytes.data(), windows != Windows::Encoder);
    const std::array<uint8_t, 4> trailer{'D', 'V', 1, uint8_t(windows)};
    std::ranges::copy(trailer, bytes.end() - kCkptTrailerBytes);
    return bytes;
  }

  bool CaptureGridCheckpoint(int slot_idx, uint64_t seq_id, size_t block, Windows windows, bool refresh) {
    const auto existing = pool_.GetGdpCheckpoint(seq_id, block);
    if (existing) {
      const auto* stored = checkpoints_.FindGrid(existing->checkpoint_id);
      if (stored && !Replace(*stored, windows, refresh)) return true;
    }
    auto bytes = ExtractCheckpoint(slot_idx, windows, true);
    const uint64_t id = checkpoints_.NextGridId();
    if (!pool_.AttachGdpCheckpoint(seq_id, block, id, StoredCheckpointBytes())) return false;
    if (existing) checkpoints_.EraseGrid(existing->checkpoint_id);
    checkpoints_.StoreGrid(id, std::move(bytes), pool_.SequenceBlockNode(seq_id, block), (block + 1) * kKvPageTokens);
    // A complete decoder can supersede an encoder-only file under the same key.
    if (SpillStore() && windows != Windows::Encoder) {
      const auto key = pool_.SequenceBlockKey(seq_id, block);
      // A refresh can replace the same window, but a decoder must never displace DSpark.
      // Check the queue first: the worker indexes the file before it clears the in-flight write.
      const bool require_mtp = refresh || windows == Windows::Dspark;
      if ((refresh && windows == Windows::Dspark) ||
          (key && !SpillStore()->HasPendingGdp(*key, require_mtp, true) &&
           !SpillStore()->HasGdpCheckpoint(*key, require_mtp, true))) {
        checkpoints_.Upgraded().insert(id);
      }
    }
    return true;
  }

  void CaptureOffGridCheckpoint(int slot_idx, uint64_t seq_id, const StateTenant& tenant, std::span<const int> ids,
                                Images imgs, Windows windows, bool refresh, bool shared) {
    const size_t n = ids.size();
    const int page = int(n / kKvPageTokens), rem = int(n % kKvPageTokens);
    const size_t tail_bytes = geom_.PartialTailBytes(rem);
    const auto key = page > 0 ? pool_.SequenceBlockKey(seq_id, size_t(page) - 1) : std::nullopt;
    const auto suffix = key ? ids.last(size_t(rem)) : ids;
    const size_t overhead = tail_bytes + suffix.size_bytes() + sizeof(OffGridEntry);
    const size_t charge = overhead + PayloadBytes(windows) + kCkptTrailerBytes;
    const auto extract = [&](OffGridEntry& c) {
      c.ckpt_bytes = ExtractCheckpoint(slot_idx, windows, false);
      c.tail_bytes.resize(tail_bytes);
      device_.TransferPartialTail(slot_idx, page, rem, c.tail_bytes.data(), /*restore=*/false);
    };

    auto match_key = key;
    auto& entries = checkpoints_.OffGrid();
    for (auto it = entries.begin(); it != entries.end(); ++it) {
      if (it->tenant != tenant || it->tokens != n) continue;
      if (!std::ranges::equal(it->suffix, it->last_full_key ? ids.last(size_t(rem)) : ids) ||
          !dsv::Dsv41ImagesPrefixMatch(it->images, imgs, cfg_.vision, n)) continue;
      if (it->last_full_key && !match_key) {
        match_key = Dsv41PrivatePrefixKey(tenant, ids, ToDsv41ImageSpanDescs(imgs, cfg_.vision));
      }
      if (it->last_full_key && it->last_full_key != match_key) continue;
      checkpoints_.TouchOffGrid(it, shared);
      if (key && !it->last_full_key) {
        std::vector<int>(suffix.begin(), suffix.end()).swap(it->suffix);
        it->last_full_key = key;
      }
      if (Replace(it->ckpt_bytes, windows, refresh)) extract(*it);
      const size_t actual = it->ckpt_bytes.size() + tail_bytes + it->suffix.size() * sizeof(int) + sizeof(OffGridEntry);
      const bool grew = actual > it->charge;
      // The entry has its new size first, so a failed allocation in EvictFor leaves the byte count correct.
      checkpoints_.RechargeOffGrid(it, actual);
      if (grew) checkpoints_.EvictFor(0, std::max(checkpoints_.CacheBudgetBytes(), 2 * actual), {}, {}, &*it);
      return;
    }
    checkpoints_.EvictForOffGrid(charge, key, ids);
    OffGridEntry entry{.tenant = tenant,
                       .last_full_key = key,
                       .tokens = n,
                       .suffix = {suffix.begin(), suffix.end()},
                       .images = dsv::ExtractDsv41CachedImageMeta(imgs, cfg_.vision, n),
                       .ckpt_bytes = {},
                       .tail_bytes = {},
                       .charge = charge};
    extract(entry);
    checkpoints_.InsertOffGrid(std::move(entry), shared);
  }

  bool RestoreCheckpoint(int slot_idx, const Match& match, Windows& windows) {
    const auto* bytes = match.off_grid ? &(**match.off_grid).ckpt_bytes : checkpoints_.FindGrid(match.grid_id);
    if (!bytes) return false;
    const auto flags = ReadWindows(*bytes);
    if (!flags) return false;
    const size_t size = match.off_grid ? PayloadBytes(*flags) + kCkptTrailerBytes : StoredCheckpointBytes();
    if (bytes->size() != size) return false;
    windows = *flags;
    device_.RestoreTurnCheckpoint(slot_idx, bytes->data(), windows != Windows::Encoder);
    if (match.off_grid) {
      auto& entry = **match.off_grid;
      if (const int rem = int(match.tokens % kKvPageTokens); rem > 0) {
        device_.TransferPartialTail(slot_idx, int(match.tokens / kKvPageTokens), rem, entry.tail_bytes.data(),
                                    /*restore=*/true);
      }
      checkpoints_.TouchOffGrid(*match.off_grid);
      return true;
    }
    checkpoints_.TouchGrid(match.grid_id);
    return true;
  }

  Match FindPagedMatch(const Lookup& lookup, bool allow_reload, size_t shared_prefix_tokens = 0) {
    const PrefixPlan plan = pool_.PlanPrefix(lookup.tenant, lookup.ids, lookup.spans);
    const size_t full_pages = plan.matched_nodes.size();
    Match best;
    for (size_t b = full_pages; b-- > 0;) {
      const size_t n = (b + 1) * kKvPageTokens;
      const auto meta = pool_.GetNodeGdpCheckpoint(plan.matched_nodes[b]);
      const auto* stored = meta ? checkpoints_.FindGrid(meta->checkpoint_id) : nullptr;
      if (!stored || !Eligible(lookup, *stored, n) || !IsImageSafe(n, lookup.images)) continue;
      best = {.tokens = n, .off_grid = {}, .grid_id = meta->checkpoint_id};
      break;
    }
    auto& entries = checkpoints_.OffGrid();
    for (auto it = entries.begin(); it != entries.end(); ++it) {
      const size_t pages = it->tokens / kKvPageTokens;
      if ((it->tokens <= best.tokens && it->tokens != shared_prefix_tokens) || pages > full_pages) continue;
      // PlanPrefix checked every full page against the tree, including the tokens
      // and parent. Its last matched hash covers the entire canonical prefix.
      if (it->last_full_key && it->last_full_key->prefix_block_hash != plan.matched_hashes[pages - 1]) continue;
      if (!CanResume(*it, lookup)) continue;
      if (it->tokens == shared_prefix_tokens) checkpoints_.MarkSharedOffGrid(*it);
      if (it->tokens > best.tokens) best = {.tokens = it->tokens, .off_grid = it, .grid_id = 0};
    }
    if (!allow_reload || !SpillStore()) return best;
    // Host checkpoints and physical pages have separate lifetimes. Peek stays RAM-only.
    // Validate a better disk candidate before it can displace a usable MTP or partial hit.
    for (size_t b = full_pages; b-- > 0;) {
      const size_t n = (b + 1) * kKvPageTokens;
      if (n <= best.tokens) break;
      if (!IsImageSafe(n, lookup.images)) continue;
      // A resident checkpoint can lack the DSpark window present on disk.
      const PageKey key{lookup.tenant, plan.matched_hashes[b],
                        ComputeBlockImageDigest(lookup.spans, b * kKvPageTokens, kKvPageTokens)};
      if (!HasDiskCheckpoint(key, lookup, n)) continue;
      std::vector<uint8_t> bytes;
      if (!SpillStore()->TryReloadGdpCheckpoint(key, bytes, StoredCheckpointBytes()) || !Eligible(lookup, bytes, n)) continue;
      if (ReadWindows(bytes) == Windows::Encoder &&
          !std::all_of(bytes.begin() + geom_.encoder_checkpoint_bytes, bytes.end() - kCkptTrailerBytes,
                       [](uint8_t byte) { return byte == 0; })) continue;
      // A new ID, not the resident one: the store can refuse the payload (budget) and the attach can fail, and the
      // node must then still name a resident checkpoint that is in the store.
      const auto resident = pool_.GetNodeGdpCheckpoint(plan.matched_nodes[b]);
      const uint64_t id = checkpoints_.NextGridId(), resident_id = resident ? resident->checkpoint_id : 0;
      const std::array<uint64_t, 2> pinned{best.grid_id, resident_id};
      const OffGridEntry* keep = best.off_grid ? &**best.off_grid : nullptr;
      if (!checkpoints_.StoreGrid(id, std::move(bytes), plan.matched_nodes[b], n, pinned, /*optional=*/true, keep))
        continue;
      if (!pool_.AttachGdpCheckpointByKey(key, uint32_t(n), id, StoredCheckpointBytes())) {
        checkpoints_.EraseGrid(id);
        continue;
      }
      if (resident_id != 0) checkpoints_.EraseGrid(resident_id);
      return {.tokens = n, .off_grid = {}, .grid_id = id};
    }
    return best;
  }

  dsv::DeepseekV41Config cfg_;
  dsv::Dsv41PagedKvGeometry geom_;
  Dsv41PagedStorage& device_;
  bool mtp_enabled_;
};

}  // namespace crucible::ffi::deepseekv41
