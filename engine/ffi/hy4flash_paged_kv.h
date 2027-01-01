// Hy4.1 Flash: pool policy, two-plane page transfers and turn checkpoints.
// The coordinator owns admission and spill. Only the transport needs HIP.
#pragma once

#include "../model/hy4flash/arena_plan.h"
#include "../runtime/paged_kv_coordinator.h"
#include "../runtime/prefill_checkpoints.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace crucible::ffi::hy4flash {
namespace h4 = ::crucible::hy4flash;

static_assert(kKvPageTokens == h4::kHy4FlashKvPageTokens && kKvMaxSegments == h4::kHy4FlashKvMaxSegments);

struct Hy4FlashPagedKvOptions {
  uint32_t pages_per_segment = h4::kHy4FlashKvDefaultPagesPerSegment;
  uint32_t min_segments = 1, initial_segments = 1, max_segments = 1, max_slots = 1;
  uint64_t reserve_bytes = 6ULL << 30;
  size_t cache_budget_bytes = 0;
  double idle_shrink_seconds = 45, cold_max_idle_seconds = 0;
  h4::Hy4KvTier tier = h4::Hy4KvTier::kBf16;
  std::optional<bool> compact_index;
  bool draft_enabled = true, exact_mode = false;
  std::string state_dir;
  int state_disk_gib = 64, state_disk_write_gib_per_day = 300;
  int state_disk_max_temp_c = 0, state_disk_write_delay_ms = 0;
  std::string spill_identity;  // Weight pack, Engram format and map digest, draft source.

  h4::Hy4FlashPagedKvGeometry Geometry() const {
    if (!h4::IsValidHy4FlashPagesPerSegment(pages_per_segment) || !h4::Hy4ValidTier(tier) ||
        !max_slots || max_slots > h4::kMaxBatchSlots || !min_segments || min_segments > initial_segments ||
        initial_segments > max_segments || max_segments > kKvMaxSegments)
      throw std::invalid_argument("Hy4.1: invalid KV pool geometry");
    return exact_mode ? h4::ComputeHy4FlashPagedKvGeometry() : h4::ComputeHy4FlashPagedKvGeometry(tier, compact_index);
  }
};

struct Hy4FlashPagedOpenResult {
  bool admitted = false;
  size_t matched_tokens = 0;
  StateTenant effective_tenant{};
  std::string error;
};

// Source s starts at base + s * pitch. The source pitch differs for normal
// segments, the overflow segment, serialized pages and serialized partial pages.
class Hy4FlashPagedStorage {
  struct Planes {
    uint8_t *kv, *keys, *scales;
    size_t pitch;
  };
  struct Binding {
    h4::Hy4DeviceSlot device;
    h4::Hy4EngramHistory* history = nullptr;
    h4::Hy4RotaryState* rotary = nullptr;
    std::vector<int32_t> gpu_ids;
    size_t used = 0;
  };

 public:
  explicit Hy4FlashPagedStorage(const Hy4FlashPagedKvOptions& o)
      : geom_(o.Geometry()), pages_(o.pages_per_segment), draft_(o.draft_enabled), slots_(o.max_slots) {}
  virtual ~Hy4FlashPagedStorage() = default;
  Hy4FlashPagedStorage(const Hy4FlashPagedStorage&) = delete;
  Hy4FlashPagedStorage& operator=(const Hy4FlashPagedStorage&) = delete;

  virtual bool TryAllocateSegment(uint32_t id) = 0;
  virtual void FreeSegment(uint32_t id) = 0;
  virtual void Synchronize() = 0;

  const h4::Hy4FlashPagedKvGeometry& Geom() const noexcept { return geom_; }
  uint32_t PagesPerSegment() const noexcept { return pages_; }
  bool HasSegment(uint32_t id) const noexcept { return id < h4::kHy4FlashKvTableSlots && host_.kv[0][id]; }
  bool Compatible(const Hy4FlashPagedKvOptions& o) const {
    const auto g = o.Geometry();
    if (g.tier != geom_.tier || g.compact_index != geom_.compact_index || o.pages_per_segment != pages_ ||
        o.max_slots != slots_.size() || o.draft_enabled != draft_ || !HasSegment(h4::kHy4FlashKvOverflowSeg)) return false;
    for (uint32_t i = 0; i < o.initial_segments; ++i) if (!HasSegment(i)) return false;
    return true;
  }

  // The caller owns the slot allocations and both host values for the lifetime of the binding.
  // The descriptor presents read-only graph inputs. This adapter writes their backing buffers.
  void AttachSlot(int slot, h4::Hy4DeviceSlot& d, h4::Hy4EngramHistory& history, h4::Hy4RotaryState& rotary) {
    if (!d.swa || !d.tails || !d.page_ids || !d.pos_dev || !d.rotary || (d.tables && d.tables != tables_) ||
        (draft_ && (!d.draft_indices || !d.accepted_hidden)))
      throw std::invalid_argument("Hy4.1: incomplete or incompatible KV slot");
    auto& b = slots_.at(size_t(slot));
    b.gpu_ids.assign(h4::kHy4PageTableEntries, h4::Hy4FlashOverflowGpuPageId(slot));
    Upload(const_cast<int32_t*>(d.page_ids), b.gpu_ids.data(), b.gpu_ids.size() * sizeof(int32_t));
    d.tables = tables_;
    b.device = d;
    b.history = &history;
    b.rotary = &rotary;
    b.used = 0;
  }

  // Update only the changed interval, including every stale ID after a shrink.
  void BindSlotPages(int slot, std::span<const int32_t> pages) {
    auto& b = Bound(slot);
    if (pages.size() >= b.gpu_ids.size()) throw std::out_of_range("Hy4.1: KV slot capacity");
    const size_t count = std::max(pages.size(), b.used);
    std::vector<int32_t> next(count);
    size_t first = count, end = 0;
    for (size_t i = 0; i < count; ++i) {
      next[i] = i < pages.size() ? Gpu(pages[i]) : h4::Hy4FlashOverflowGpuPageId(slot);
      if (b.gpu_ids[i] == next[i]) continue;
      first = std::min(i, first);
      end = i + 1;
    }
    if (first < end) {
      Upload(const_cast<int32_t*>(b.device.page_ids) + first, next.data() + first,
             (end - first) * sizeof(int32_t));
      std::copy(next.begin() + std::ptrdiff_t(first), next.begin() + std::ptrdiff_t(end),
                b.gpu_ids.begin() + std::ptrdiff_t(first));
    }
    b.used = pages.size();
  }

  void CopyPageRows(int32_t dst, int32_t src, int tokens) {
    CopyRows(Page(Gpu(dst)), Page(Gpu(src)), tokens);
  }
  void CopyOverflowToPage(int slot, int32_t dst, int tokens) {
    Bound(slot);
    CopyRows(Page(Gpu(dst)), Page(h4::Hy4FlashOverflowGpuPageId(slot)), tokens);
  }
  void ExtractKvPage(int32_t pid, uint8_t* dst) {
    CopyRows(Flat(kKvPageTokens), Page(Gpu(pid)), kKvPageTokens);
    Download(dst, staging_, geom_.page_payload_bytes);
  }
  void RestoreKvPage(int32_t pid, const uint8_t* src) {
    const auto page = Page(Gpu(pid));
    Upload(staging_, src, geom_.page_payload_bytes);
    CopyRows(page, Flat(kKvPageTokens), kKvPageTokens);
  }
  void TransferPartialTail(int slot, size_t page, int rem, uint8_t* bytes, bool restore) {
    const auto& b = Bound(slot);
    const size_t size = geom_.PartialTailBytes(rem);
    if (page >= b.used || !size) throw std::out_of_range("Hy4.1: invalid partial KV page");
    const auto live = Page(b.gpu_ids[page]);
    if (restore) {
      Upload(staging_, bytes, size);
      CopyRows(live, Flat(rem), rem);
    } else {
      CopyRows(Flat(rem), live, rem);
      Download(bytes, staging_, size);
    }
  }

  size_t TurnCheckpointBytes() const noexcept { return h4::Hy4TurnCheckpointBytes(draft_); }
  bool HistoryMatches(int slot, std::span<const int> ids) {
    const auto& h = *Bound(slot).history;
    return !ids.empty() && h.previous == ids.back() && h.older == (ids.size() == 1 ? h4::kPad : ids[ids.size() - 2]);
  }
  std::vector<uint8_t> ExtractTurnCheckpoint(int slot) {
    const auto& b = Bound(slot);
    std::vector<uint8_t> bytes(TurnCheckpointBytes());
    auto* cursor = bytes.data();
    VisitFixed(b.device, [&](void* device, size_t n) {
      Download(cursor, device, n);
      cursor += n;
    });
    std::memcpy(cursor, b.history, sizeof(*b.history));
    std::memcpy(cursor + sizeof(*b.history), b.rotary, sizeof(*b.rotary));
    return bytes;
  }
  void RestoreTurnCheckpoint(int slot, std::span<const uint8_t> bytes, int32_t position) {
    if (bytes.size() != TurnCheckpointBytes()) throw std::logic_error("Hy4.1: incomplete turn checkpoint");
    auto& b = Bound(slot);
    const auto* cursor = bytes.data();
    VisitFixed(b.device, [&](void* device, size_t n) {
      Upload(device, cursor, n);
      cursor += n;
    });
    Upload(const_cast<int32_t*>(b.device.pos_dev), &position, sizeof(position));
    Upload(const_cast<h4::Hy4RotaryState*>(b.device.rotary), cursor + sizeof(*b.history), sizeof(*b.rotary));
    std::memcpy(b.history, cursor, sizeof(*b.history));
    std::memcpy(b.rotary, cursor + sizeof(*b.history), sizeof(*b.rotary));
  }

 protected:
  // Each plane copy transfers all 12 sources on the same stream. Upload and
  // Download finish using the host buffer before they return.
  virtual void CopyPlane(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width) = 0;
  virtual void Upload(void* dst, const void* src, size_t bytes) = 0;
  virtual void Download(void* dst, const void* src, size_t bytes) = 0;
  void InitTables(h4::Hy4FlashKvSegTables* tables, uint8_t* staging) {
    tables_ = tables;
    staging_ = staging;
  }
  void SetSegment(uint32_t id, uint8_t* base) {
    const size_t pages = SegmentPages(id);
    std::array<uint8_t*, h4::kHy4FlashKvMaxSources> prev_kv{}, prev_index{};
    for (int s = 0; s < geom_.num_sources; ++s) {
      prev_kv[s] = host_.kv[s][id];
      prev_index[s] = host_.index[s][id];
      host_.kv[s][id] = base ? base + geom_.SegmentKvOffset(s, pages) : nullptr;
      host_.index[s][id] = base ? base + geom_.SegmentIndexOffset(s, pages) : nullptr;
    }
    try {
      Upload(tables_, &host_, sizeof(host_));
    } catch (...) {
      for (int s = 0; s < geom_.num_sources; ++s) {
        host_.kv[s][id] = prev_kv[s];
        host_.index[s][id] = prev_index[s];
      }
      throw;
    }
  }

 private:
  Binding& Bound(int slot) {
    auto& b = slots_.at(size_t(slot));
    if (!b.history) throw std::logic_error("Hy4.1: unattached KV slot");
    return b;
  }
  size_t SegmentPages(uint32_t id) const { return id < kKvMaxSegments ? pages_ : slots_.size(); }
  int32_t Gpu(int32_t pool_pid) const {
    const auto id = h4::EncodeHy4FlashGpuPageId(pool_pid, pages_);
    if (id < 0 || !HasSegment(h4::Hy4FlashGpuSegment(id))) throw std::out_of_range("Hy4.1: absent KV segment");
    return id;
  }
  Planes Page(int32_t id) const {
    const auto segment = h4::Hy4FlashGpuSegment(id), local = h4::Hy4FlashLocalPage(id);
    auto* index = host_.index[0][segment];
    return {host_.kv[0][segment] + geom_.KvOffset(local, 0), index + geom_.IndexKeyOffset(local, 0),
            geom_.compact_index ? index + geom_.IndexScaleOffset(local, 0) : nullptr,
            geom_.SegmentAllocBytes(SegmentPages(segment)) / geom_.num_sources};
  }
  Planes Flat(size_t tokens) const {
    const size_t kv = tokens * geom_.kv_row_bytes, groups = tokens / h4::kIdxGroup;
    auto* index = staging_ + kv;
    return {staging_, index, geom_.compact_index ? index + groups * h4::kIdxDim : nullptr,
            kv + groups * geom_.index_row_bytes};
  }
  void CopyRows(Planes dst, Planes src, int tokens) {
    if (tokens <= 0 || tokens > int(kKvPageTokens)) throw std::out_of_range("Hy4.1: invalid KV copy length");
    CopyPlane(dst.kv, dst.pitch, src.kv, src.pitch, tokens * geom_.kv_row_bytes);
    const size_t groups = tokens / h4::kIdxGroup;
    if (!groups) return;
    const size_t key_bytes = geom_.compact_index ? h4::kIdxDim : geom_.index_row_bytes;
    CopyPlane(dst.keys, dst.pitch, src.keys, src.pitch, groups * key_bytes);
    if (geom_.compact_index) CopyPlane(dst.scales, dst.pitch, src.scales, src.pitch, groups * (h4::kIdxDim / 32));
  }
  template<class F>
  void VisitFixed(const h4::Hy4DeviceSlot& slot, F visit) const {
    visit(slot.swa, h4::kSwaRingBytes);
    visit(slot.tails, h4::kGroupTailBytes);
    if (draft_) {
      visit(slot.draft_indices, h4::kDraftIndexBytes);
      visit(slot.accepted_hidden, h4::kHidden * sizeof(float));
    }
  }

  h4::Hy4FlashPagedKvGeometry geom_;
  uint32_t pages_;
  bool draft_;
  std::vector<Binding> slots_;
  h4::Hy4FlashKvSegTables host_{};
  h4::Hy4FlashKvSegTables* tables_ = nullptr;
  uint8_t* staging_ = nullptr;
};

struct Hy4FlashTailCheckpoint {
  std::optional<PageKey> last_full_key;
  BlockDigest suffix_hash;
  size_t tokens, charge;
  std::vector<uint8_t> state, rows;
  std::vector<int> suffix;  // the tokens after the last full page
  CheckpointRecord record{};
  size_t TokenCount() const noexcept { return tokens; }
  std::span<const int> Suffix() const noexcept { return suffix; }
};

class Hy4FlashPagedKvPolicy : public PagedStoragePolicy<Hy4FlashPagedStorage> {
 public:
  using PagedStoragePolicy::PagedStoragePolicy;
  using OffGridEntry = Hy4FlashTailCheckpoint;
  static constexpr std::string_view kFamilyLabel = "hy4flash", kBypassTag = "hy4flash-private-v1";
  static constexpr bool kBindOnGrowthOnly = true;
  void CopyRelocatedPage(int32_t dst, int32_t src, int rows) { storage_.CopyPageRows(dst, src, rows); }
  void CopyOverflowToPage(int slot, int32_t dst, int rows) { storage_.CopyOverflowToPage(slot, dst, rows); }
  void OnDecodeCowCopy(const CowCopyDesc&) {
    // Decode already wrote its rows. Copying here would leave the other reader's page corrupted.
    throw std::logic_error("Hy4.1: decode wrote a shared tail page");
  }
};

class Hy4FlashPagedKvManager : public PagedKvCoordinator<Hy4FlashPagedKvPolicy> {
  using Images = std::span<const ImageSpanDesc>;
  using Tokens = std::span<const int>;
  using Tail = CheckpointStore::OffGridIterator;
  struct Match {
    size_t tokens = 0;
    uint64_t grid_id = 0;
    std::optional<Tail> tail;
  };
  struct Prefix {
    StateTenant tenant;
    Tokens ids;
    Images images;

    // Only the suffix is private. Chain it to the last canonical block, including
    // images that straddle the last full block and the partial page.
    BlockDigest TailHash(size_t n, const BlockDigest& parent) const {
      const size_t rem = n % kKvPageTokens, start = n - rem;
      return ComputePrefixBlockHash(tenant, parent, ids.subspan(start, rem), ComputeBlockImageDigest(images, start, rem));
    }
    bool Safe(size_t n) const {
      return std::ranges::none_of(images, [n](const auto& image) {
        return image.offset >= 0 && size_t(image.offset) < n && image.end > int(n);
      });
    }
    bool Matches(const OffGridEntry& e, const BlockDigest& parent) const {
      return e.tokens <= ids.size() && Safe(e.tokens) && TailHash(e.tokens, parent) == e.suffix_hash;
    }
  };

 public:
  Hy4FlashPagedKvManager(Hy4FlashPagedStorage& device, const Hy4FlashPagedKvOptions& opts)
      : PagedKvCoordinator(Hy4FlashPagedKvPolicy(device), Config(device, opts), device.TurnCheckpointBytes(),
                           opts.cache_budget_bytes),
        device_(device), exact_(opts.exact_mode),
        identity_(nemochonk::KvPageSpillStore::ComputeRuntimeIdentity(config_.spill_identity)) {}

  const h4::Hy4FlashPagedKvGeometry& Geom() const { return device_.Geom(); }
  size_t StoredCheckpointBytes() const { return checkpoints_.GridEntryBytes(); }
  std::vector<size_t> PrefillCheckpoints(PrefillCheckpointPlan plan) const {
    plan.exact_mode |= exact_;
    return CollectPrefillCheckpoints(plan);
  }
  size_t PeekMatchTokens(const StateTenant& tenant, std::string_view policy, Tokens ids, Images images = {},
                         std::string_view cache_control = "auto") {
    if (!CanHit(ids, cache_control)) return 0;
    return Find({PolicyTenant(tenant, policy), ids.first(ids.size() - 1), images}, false).tokens;
  }
  Hy4FlashPagedOpenResult OpenSequence(int slot, uint64_t request, uint64_t seq, const StateTenant& tenant,
                                       std::string_view policy, Tokens ids, Images images = {},
                                       std::string_view cache_control = "auto", bool allow_hit = true,
                                       PrefixUse use = PrefixUse::Prompt, size_t shared_start = 0) {
    Hy4FlashPagedOpenResult out;
    if (!BeginOpen(slot, seq, out.error)) return out;
    if (ids.empty() || ids.size() > h4::kMaxContext) {
      out.error = "Hy4.1: invalid KV prompt length";
      return out;
    }
    if (KvPagePool::PagesForTokens(ids.size()) > pool_.MaxTotalPages()) {
      out.error = std::string(Hy4FlashPagedKvPolicy::kFamilyLabel) + ": prompt exceeds unified KV pool capacity";
      return out;
    }
    out.effective_tenant = cache_control == "bypass" ? BypassTenant() : PolicyTenant(tenant, policy);
    Match match;
    if (allow_hit && CanHit(ids, cache_control)) {
      // Always run at least the final input to produce logits.
      const Prefix prefix{out.effective_tenant, ids.first(ids.size() - 1), images};
      if (SpillStore()) Reload(prefix);
      match = Find(prefix, true);
    }
    out.matched_tokens = match.tokens;
    out.admitted = AdmitAndBind(slot, request, seq, out.effective_tenant, ids, images, out.matched_tokens, out.error,
                                [&] { return Restore(slot, match); }, use);
    if (!out.admitted) out.matched_tokens = 0;
    checkpoints_.MarkSharedGridPrefix(seq, shared_start, out.matched_tokens);
    return out;
  }

  // Call before writing a fork. OpenSequence itself only shares completed pages.
  bool MakeTailPrivate(int slot, uint64_t seq) {
    if (!seq || storage_.FindSlot(seq) != slot) return false;
    const auto result = pool_.MakeTailPrivate(seq, CheapClock());
    if (!result.ok) return false;
    if (const auto& copy = result.cow_copy) {
      checkpoints_.ReclaimEvicted(pool_);
      device_.CopyPageRows(copy->dst_page_id, copy->src_page_id, int(copy->partial_len));
      storage_.BindSlotPages(slot, PageSpan(seq));
    }
    return true;
  }

  // The caller has settled rollback and advanced host state through the written inputs.
  // pos_dev still names the first row of the last pass, not the committed boundary.
  bool CaptureCheckpoint(int slot, uint64_t seq, const StateTenant& tenant, Tokens ids, Images images = {},
                         bool refresh = false, size_t shared_prefix_tokens = 0) {
    const auto view = pool_.GetSequenceView(seq);
    const size_t n = ids.size(), blocks = n / kKvPageTokens;
    const Prefix prefix{tenant, ids, images};
    if (!view || !n || view->tenant != tenant || storage_.FindSlot(seq) != slot || n != WrittenTokens(seq) ||
        (exact_ && n < view->token_count) || !prefix.Safe(n) || !device_.HistoryMatches(slot, ids)) return false;
    const auto key = blocks ? pool_.SequenceBlockKey(seq, blocks - 1) : std::nullopt;
    if (blocks && !key) return false;
    PruneOrphans();
    const bool shared = n == shared_prefix_tokens;
    if (n % kKvPageTokens) return CaptureTail(slot, prefix, key, refresh, shared);
    const auto previous = pool_.GetGdpCheckpoint(seq, blocks - 1);
    if (!refresh && previous && checkpoints_.FindGrid(previous->checkpoint_id)) {
      if (shared) checkpoints_.MarkSharedGrid(previous->checkpoint_id);
      return true;
    }
    const auto id = checkpoints_.NextGridId();
    auto bytes = device_.ExtractTurnCheckpoint(slot);
    checkpoints_.StoreGrid(id, std::move(bytes), pool_.SequenceBlockNode(seq, blocks - 1), n);
    if (!pool_.AttachGdpCheckpoint(seq, blocks - 1, id, StoredCheckpointBytes())) {
      checkpoints_.EraseGrid(id);
      return false;
    }
    if (previous) checkpoints_.EraseGrid(previous->checkpoint_id);
    if (shared) checkpoints_.MarkSharedGrid(id);
    if (refresh && SpillStore()) checkpoints_.Upgraded().insert(id);
    return true;
  }

  // A verify step can cross the 512-token boundary without landing on it.
  bool MaybeCaptureDecodeCheckpoint(int slot, uint64_t seq, const StateTenant& tenant, Tokens ids,
                                    size_t committed, Images images = {}, bool refresh = false) {
    const size_t n = ids.size();
    if (!committed || committed > n || n != SequencePoolTokenCount(seq) ||
        (n - committed) / h4::kSwaWindow == n / h4::kSwaWindow) return false;
    return CaptureCheckpoint(slot, seq, tenant, ids, images, refresh);
  }

 private:
  static KvSegmentControllerConfig Config(const Hy4FlashPagedStorage& device, const Hy4FlashPagedKvOptions& o) {
    if (!device.Compatible(o) || (!o.state_dir.empty() && o.spill_identity.empty()))
      throw std::invalid_argument("Hy4.1: incompatible KV storage or missing spill identity");
    constexpr PagedKvSegmentLimits limits{h4::kHy4FlashKvDefaultPagesPerSegment, h4::kHy4FlashKvMaxPagesPerSeg,
                                         h4::kHy4FlashKvMaxSegments};
    const auto& g = device.Geom();
    auto config = MakePagedKvConfig(o, g, limits, "hy4flash");
    config.spill_identity += "|hy4flash-v1|tier=" + std::to_string(int(g.tier)) + "|compact=" +
        std::to_string(g.compact_index) + "|draft=" + std::to_string(o.draft_enabled) + "|exact=" +
        std::to_string(o.exact_mode);
    return config;
  }
  StateTenant PolicyTenant(const StateTenant& base, std::string_view policy) const {
    Sha256 hash;
    hash.Update(identity_.data(), identity_.size());
    hash.Update(base.data(), base.size());
    if (!policy.empty()) hash.Update(reinterpret_cast<const uint8_t*>(policy.data()), policy.size());
    return hash.Digest();
  }
  static bool CanHit(Tokens ids, std::string_view control) {
    return ids.size() > 1 && ids.size() <= h4::kMaxContext && control != "bypass" && control != "refresh";
  }
  bool CaptureTail(int slot, const Prefix& p, const std::optional<PageKey>& key, bool refresh, bool shared) {
    const size_t n = p.ids.size();
    const int rem = int(n % kKvPageTokens);
    const auto hash = p.TailHash(n, key ? key->prefix_block_hash : BlockDigest{});
    auto& tails = checkpoints_.OffGrid();
    auto prior = std::ranges::find(tails, hash, &OffGridEntry::suffix_hash);
    if (prior != tails.end() && !refresh) {
      checkpoints_.TouchOffGrid(prior, shared);
      return true;
    }
    const size_t tail_bytes = Geom().PartialTailBytes(rem);
    const auto suffix = p.ids.last(size_t(rem));
    const size_t charge = sizeof(OffGridEntry) + StoredCheckpointBytes() + tail_bytes + suffix.size_bytes();
    OffGridEntry entry{key, hash, n, charge, device_.ExtractTurnCheckpoint(slot), std::vector<uint8_t>(tail_bytes),
                       {suffix.begin(), suffix.end()}};
    device_.TransferPartialTail(slot, n / kKvPageTokens, rem, entry.rows.data(), false);
    if (prior != tails.end()) checkpoints_.EraseOffGrid(prior);
    checkpoints_.EvictForOffGrid(charge, key, p.ids);
    checkpoints_.InsertOffGrid(std::move(entry), shared);
    return true;
  }
  void Reload(const Prefix& p) {
    const auto tail = [&](const PageKey& key, size_t blocks) {
      return std::ranges::any_of(checkpoints_.OffGrid(), [&](const auto& e) {
        return e.tokens / kKvPageTokens == blocks && e.last_full_key == key && p.Matches(e, key.prefix_block_hash);
      });
    };
    const auto useful = [&](const PageKey& key, size_t blocks) {
      return tail(key, blocks) || (p.Safe(blocks * kKvPageTokens) && SpillStore()->HasGdpCheckpoint(key));
    };
    ReloadSpilledPrefix(p.tenant, p.ids, p.images, tail, useful);
  }
  Match Find(const Prefix& p, bool disk) {
    const auto plan = pool_.PlanPrefix(p.tenant, p.ids, p.images);
    Match best;
    auto& entries = checkpoints_.OffGrid();
    for (auto it = entries.begin(); it != entries.end(); ++it) {
      const size_t blocks = it->tokens / kKvPageTokens;
      if (it->tokens <= best.tokens || blocks > plan.matched_nodes.size()) continue;
      const auto parent = blocks ? plan.matched_hashes[blocks - 1] : BlockDigest{};
      if (p.Matches(*it, parent)) best = {it->tokens, 0, it};
    }
    for (size_t b = plan.matched_nodes.size(); b > 0; --b) {
      const size_t n = b * kKvPageTokens;
      if (n <= best.tokens) break;
      if (!p.Safe(n)) continue;
      const auto meta = pool_.GetNodeGdpCheckpoint(plan.matched_nodes[b - 1]);
      if (meta && checkpoints_.FindGrid(meta->checkpoint_id)) return {n, meta->checkpoint_id, {}};
      if (!disk || !SpillStore()) continue;
      const PageKey key{p.tenant, plan.matched_hashes[b - 1],
                        ComputeBlockImageDigest(p.images, n - kKvPageTokens, kKvPageTokens)};
      if (!SpillStore()->HasGdpCheckpoint(key)) continue;
      std::vector<uint8_t> bytes;
      if (!SpillStore()->TryReloadGdpCheckpoint(key, bytes, StoredCheckpointBytes())) continue;
      // A shorter host tail stays valid until both the read and the attach succeed.
      const auto id = checkpoints_.NextGridId();
      const auto* keep = best.tail ? &**best.tail : nullptr;
      if (!checkpoints_.StoreGrid(id, std::move(bytes), plan.matched_nodes[b - 1], n, {}, true, keep)) continue;
      if (pool_.AttachGdpCheckpointByKey(key, uint32_t(n), id, StoredCheckpointBytes())) return {n, id, {}};
      checkpoints_.EraseGrid(id);
    }
    return best;
  }
  bool Restore(int slot, const Match& match) {
    if (match.tail) {
      auto& e = **match.tail;
      device_.TransferPartialTail(slot, e.tokens / kKvPageTokens, int(e.tokens % kKvPageTokens), e.rows.data(), true);
      device_.RestoreTurnCheckpoint(slot, e.state, int(e.tokens));
      checkpoints_.TouchOffGrid(*match.tail);
      return true;
    }
    const auto* state = checkpoints_.FindGrid(match.grid_id);
    if (!state) return false;
    device_.RestoreTurnCheckpoint(slot, *state, int(match.tokens));
    checkpoints_.TouchGrid(match.grid_id);
    return true;
  }

  Hy4FlashPagedStorage& device_;
  bool exact_;
  StateTenant identity_;
};

}  // namespace crucible::ffi::hy4flash
