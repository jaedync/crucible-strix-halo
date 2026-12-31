// Included after Engine. Snapshots never refer to mutable engine storage.
#pragma once
#include "conversation_resume.h"
#include "../layers/cache_storage.h"
#include "../gfx1151/pinned_allocator.h"
#include "lazy_snapshot.h"
#include "paged_snapshot_io.h"
#include "snapshot_bytes.h"
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>

struct ConversationSnapshot {
  std::vector<int> hist;
  RetainedPrefix retained;
  ConversationResume resume;
  SnapshotBytes bytes;
  std::vector<std::pair<int, int>> qsa_layout;
  bool qsa_pool_bf16 = kQsaPoolBf16;
  int kv_layout = kQsaKvLayoutFp16;
};
// a held snapshot whose rows [0, rows) the stream still holds bit for bit (BatchPrefixCache tracks it per slot).
struct SaveBase {
  std::shared_ptr<const ConversationSnapshot> snapshot;
  size_t rows = 0;
};
struct ConversationStateIO {
  static bool StatePoolBf16(const auto& s) {
    if constexpr (requires { s.qsa_pool_bf16; }) return s.qsa_pool_bf16;
    return kQsaPoolBf16;
  }
  static bool CachePoolBf16(const auto& c) {
    if constexpr (requires { c.pool_bf16; }) return c.pool_bf16;
    return kQsaPoolBf16;
  }
  static int StateKvLayout(const auto& s) {
    if constexpr (requires { s.qsa_kv_layout; }) return s.qsa_kv_layout;
    return kQsaKvLayoutFp16;
  }
  static int CacheKvLayout(const auto& c) {
    if constexpr (requires { c.kv_layout; }) return c.kv_layout;
    return kQsaKvLayoutFp16;
  }
  // The bytes that a save of `n` rows takes from `base` instead of the device: per trunk QSA layer, K and V rows,
  // raw key rows (not the compact ring) and the pool blocks below the shared rows. The MTP layer, the fixed-size state
  // and the stacks are always copied. Empty when the trunk layouts or the base size do not match.
  struct SharedSpan { const void* pointer; size_t base_offset, bytes; };
  static constexpr size_t kSharedRowStep = 128;  // a pool block: rows below it share no block with later rows
  // `n`: the settled rows of the new save (Settled: its length less its pending replay rows, which the last verify
  // pass wrote after the base was held; a review L3).
  static size_t Settled(const ConversationResume& r) {
    const size_t replay = size_t(std::max(r.replay, 0));
    return r.length > replay ? r.length - replay : 0;
  }
  static std::vector<SharedSpan> SharedSpans(const SequenceState& state, size_t n, const SaveBase& base) {
    if (!base.snapshot) return {};
    const ConversationSnapshot& held = *base.snapshot;
    const size_t held_rows = held.hist.size(), replay = size_t(std::max(held.resume.replay, 0));
    size_t rows = std::min({base.rows, n, held_rows > replay ? held_rows - replay : 0});
    rows -= rows % kSharedRowStep;
    if (!rows) return {};
    if (held.qsa_pool_bf16 != StatePoolBf16(state)) return {};
    if (held.kv_layout != StateKvLayout(state)) return {};
    auto trunk = held.qsa_layout;
    std::erase_if(trunk, [](const auto& item) { return item.first == kLayers; });
    if (trunk != Layout(state, false)) return {};
    size_t offset = 0;
    for (const auto& span : state.FixedSpans()) offset += span.bytes;
    const auto mtp = std::find_if(held.qsa_layout.begin(), held.qsa_layout.end(),
                                  [](const auto& item) { return item.first == kLayers; });
    const size_t mpos = size_t(std::max(held.resume.mpos, 0));
    const auto state_kv = KvqLayoutDesc(StateKvLayout(state));
    const size_t mtp_bytes = (mtp != held.qsa_layout.end())
                                 ? (mpos * state_kv.TotalPosBytes() + QsaRawSnapshotBytes(mtp->second, mpos) +
                                    (mpos ? QsaPoolBytes(int(mpos), StatePoolBf16(state)) : 0))
                                 : 0;
    bool mtp_accounted = (mtp == held.qsa_layout.end());
    std::vector<SharedSpan> shared;
    for (const auto& [l, c] : state.qc) {
      // Spans() serializes qc in ascending map-key order (0..47, 48=MTP, 1000+=looped QSA).
      // Account for MTP bytes at key kLayers so looped QSA offsets stay exact (W10-C2).
      if (!mtp_accounted && l >= kLayers) {
        offset += mtp_bytes;
        mtp_accounted = true;
      }
      if (l == kLayers) continue;
      const bool bf16 = CachePoolBf16(c);
      const auto kv_desc = KvqLayoutDesc(CacheKvLayout(c));
      const size_t k_held = held_rows * kv_desc.k_pos_bytes;
      const size_t v_held = held_rows * kv_desc.v_pos_bytes;
      const size_t raw = QsaRawSnapshotBytes(c.raw_slots, held_rows);
      const size_t pool = QsaPoolBytes(int(held_rows), bf16);
      shared.push_back({c.k, offset, rows * kv_desc.k_pos_bytes});
      shared.push_back({c.v, offset + k_held, rows * kv_desc.v_pos_bytes});
      if (!c.raw_slots) shared.push_back({c.ik_raw, offset + k_held + v_held, QsaRawSnapshotBytes(0, rows)});
      shared.push_back({c.ik_pool, offset + k_held + v_held + raw, QsaPoolBytes(int(rows), bf16)});
      offset += k_held + v_held + raw + pool;
    }
    // The rest of the base: trailing MTP rows (when no looped QSA layers >= kLayers exist) and the two stacks.
    if (!mtp_accounted) offset += mtp_bytes;
    offset += sizeof(float) * (kMaxRows + 1) * kWide + sizeof(float) * kWide;
    if (offset != held.bytes.size()) return {};
    return shared;
  }
  // The bytes of those spans that a save shares (whole host chunks only, SnapshotBytes::Compose).
  static size_t SharedBytes(const SequenceState& state, size_t n, const SaveBase& base,
                            std::vector<const void*>* owners = nullptr) {
    size_t bytes = 0;
    for (const auto& span : SharedSpans(state, n, base))
      bytes += base.snapshot->bytes.ShareableBytes(span.base_offset, span.bytes, owners);
    return bytes;
  }
  // The chunks of the base that those spans share: the save keeps them, so an eviction of the base does not free them.
  static std::vector<const void*> SharedOwners(const SequenceState& state, size_t n, const SaveBase& base) {
    std::vector<const void*> owners;
    SharedBytes(state, n, base, &owners);
    return owners;
  }
  static void Validate(Engine& e, const SequenceState& state, const ConversationResume& r,
                       size_t length, float* stk, float* carry, bool require_mtp = true) {
    const bool owned = std::any_of(e.sequences_.begin(), e.sequences_.end(),
                                  [&](const auto& s) { return s.get() == &state; });
    if (!owned || !stk || !carry) throw std::runtime_error("snapshot needs an owned stream and request stacks");
    const int max_rows = [](const auto& s) {
      if constexpr (requires { s.borrowed_loop_ctx; }) {
        if (s.borrowed_loop_ctx > 0) return std::min(s.capacity, s.borrowed_loop_ctx);
      }
      return s.capacity;
    }(state);
    if (r.length != length || length > size_t(max_rows) || r.mpos < 0 || r.mpos > state.mtp_capacity)
      throw std::runtime_error("invalid conversation snapshot position");
    if (require_mtp && r.mpos > 0 && !state.qc.contains(kLayers))
      throw std::runtime_error("snapshot MTP position needs an allocated MTP cache");
    if (!r.logits.empty() && r.logits.size() != kVocab)
      throw std::runtime_error("snapshot target logit shape changed");
  }
  static std::vector<std::pair<int, int>> Layout(const SequenceState& state, bool include_mtp = true) {
    std::vector<std::pair<int, int>> layout;
    for (const auto& [layer, cache] : state.qc) {
      if (layer == kLayers && !include_mtp) continue;
      if (cache.raw_slots != 0 && cache.raw_slots != kQsaRawSlots)
        throw std::runtime_error("unsupported raw cache layout");
      layout.emplace_back(layer, cache.raw_slots);
    }
    return layout;
  }
  // The snapshot bytes before the QSA layers (the fixed-size state) and after them (the request stacks), in Spans
  // order. The NVMe tier's block plan needs them (state_blocks.h); another size there gives one state file.
  static uint64_t HeadBytes(const SequenceState& state) {
    uint64_t bytes = 0;
    for (const auto& span : state.FixedSpans()) bytes += span.bytes;
    return bytes;
  }
  static constexpr uint64_t kTailBytes = sizeof(float) * (kMaxRows + 1) * kWide + sizeof(float) * kWide;
  static std::vector<DeviceSpan> Spans(const SequenceState& state, size_t n, int mpos,
                                       float* stk, float* carry, bool include_mtp = true) {
    std::vector<DeviceSpan> spans;
    const auto add = [&](void* p, size_t bytes) { if (bytes) spans.push_back({p, bytes}); };
    for (const auto& span : state.FixedSpans()) add(const_cast<void*>(span.pointer), span.bytes);
    for (const auto& [l, c] : state.qc) {
      if (l == kLayers && !include_mtp) continue;
      const size_t length = l == kLayers ? size_t(mpos) : n;
      // The sizes of the NVMe tier's block plan (state_blocks.h): one formula for both.
      const auto sizes = QsaSnapshotSpans(CacheKvLayout(c), c.raw_slots, length, CachePoolBf16(c));
      add(c.k, sizes[0].bytes);
      add(c.v, sizes[1].bytes);
      add(c.ik_raw, sizes[2].bytes);
      add(c.ik_pool, sizes[3].bytes);
    }
    add(stk, sizeof(float) * (kMaxRows + 1) * kWide);
    add(carry, sizeof(float) * kWide);
    return spans;
  }
  // The MTP rows that a restore allocates the MTP cache for (the snapshot holds them; the stream does not yet).
  static size_t MtpBytes(const SequenceState& state, size_t n) {
    return n * KvqTotalPositionBytes(StateKvLayout(state)) +
           QsaRawSnapshotBytes(state.compact_state ? kQsaRawSlots : 0, n) +
           QsaPoolBytes(int(n), StatePoolBf16(state));
  }
  // The bytes that Save copies for `rows` rows of this stream, with MTP rows up to `rows` when `mtp`, also before the
  // stream has its MTP cache.
  static size_t SaveBytes(const SequenceState& state, size_t rows, bool mtp) {
    rows = std::min(rows, size_t(state.capacity));
    const size_t mpos = mtp ? std::min(rows, size_t(state.mtp_capacity)) : 0;
    size_t bytes = 0;
    for (const auto& span : Spans(state, rows, int(mpos), nullptr, nullptr)) bytes += span.bytes;
    if (mpos && !state.qc.contains(kLayers)) bytes += MtpBytes(state, mpos);
    return bytes;
  }
  static size_t Bytes(Engine& e, const SequenceState& state, const ConversationResume& r,
                      float* stk, float* carry) {
    return BytesAt(e, state, r, state.hist.size(), stk, carry);
  }
  // The bytes of a save of the first `length` rows (a Frontier point below the stream's rows, slot_checkpoint_io.h).
  static size_t BytesAt(Engine& e, const SequenceState& state, const ConversationResume& r, size_t length,
                        float* stk, float* carry) {
    Validate(e, state, r, length, stk, carry);
    size_t bytes = sizeof(ConversationSnapshot) + length * sizeof(int) * 2;
    bytes += r.logits.size() * sizeof(float) + r.pending_tokens.size() * sizeof(int);
    bytes += Layout(state).size() * sizeof(std::pair<int, int>);
    for (const auto& span : Spans(state, r.length, r.mpos, stk, carry)) bytes += span.bytes;
    return bytes;
  }
  // With `base`, the snapshot shares the base's whole chunks of SharedSpans and copies only the other bytes.
  static std::shared_ptr<const ConversationSnapshot> Save(Engine& e, const SequenceState& state,
      const ConversationResume& r, float* stk, float* carry, const SaveBase& base = {}) {
    return SaveAt(e, state, r, stk, carry, base, state.hist, state.retained, {});
  }
  // A span of the stream whose bytes a save reads from another device buffer of the same size.
  struct SpanSource { const void* live; const void* source; size_t bytes; };
  // Points each span of `spans` that `sources` names at its other buffer (SaveAt; SlotCheckpointIO::CopyTo).
  static void UseSources(std::vector<DeviceSpan>& spans, std::span<const SpanSource> sources) {
    for (auto& span : spans)
      for (const auto& source : sources)
        if (span.pointer == source.live) {
          if (span.bytes != source.bytes) throw std::logic_error("snapshot span source has another size");
          span.pointer = source.source;
        }
  }
  // A frontier can substitute addresses. Keep the first hit for aliases and use the original
  // search on a collision. An odd divisor spreads the aligned device addresses over the table.
  static std::vector<SnapshotBytes::Part> SharedParts(std::span<const DeviceSpan> spans,
                                                      std::span<const SharedSpan> shared,
                                                      const SnapshotBytes& base) {
    std::vector<const SharedSpan*> index(shared.size() * 2 + 1);
    const auto slot = [&](const void* pointer) -> const SharedSpan*& {
      return index[reinterpret_cast<uintptr_t>(pointer) % index.size()];
    };
    for (const auto& item : shared) {
      auto& first = slot(item.pointer);
      if (!first) first = &item;
    }
    std::vector<SnapshotBytes::Part> parts;
    parts.reserve(spans.size() + shared.size());
    for (const auto& span : spans) {
      const auto* match = slot(span.pointer);
      if (match && match->pointer != span.pointer) {
        const auto it = std::ranges::find(shared, span.pointer, &SharedSpan::pointer);
        match = it == shared.end() ? nullptr : &*it;
      }
      if (!match || !match->bytes) {
        parts.push_back({span.pointer, span.bytes});
        continue;
      }
      parts.push_back({span.pointer, match->bytes, &base, match->base_offset});
      if (span.bytes > match->bytes)
        parts.push_back({static_cast<const uint8_t*>(span.pointer) + match->bytes, span.bytes - match->bytes});
    }
    return parts;
  }
  // Save of the first `hist.size()` rows, with the host-side history and counters of that state, and some spans
  // read from `sources` (a Frontier point: SlotCheckpointIO::SaveFrom). The other spans are the stream's own.
  static std::shared_ptr<const ConversationSnapshot> SaveAt(Engine& e, const SequenceState& state,
      const ConversationResume& r, float* stk, float* carry, const SaveBase& base, std::span<const int> hist,
      const RetainedPrefix& retained, std::span<const SpanSource> sources) {
    Validate(e, state, r, hist.size(), stk, carry);
    auto snapshot = std::make_shared<ConversationSnapshot>();
    snapshot->hist.assign(hist.begin(), hist.end());
    snapshot->retained = retained;
    snapshot->resume = r;
    snapshot->qsa_layout = Layout(state);
    snapshot->qsa_pool_bf16 = StatePoolBf16(state);
    snapshot->kv_layout = StateKvLayout(state);
    auto spans = Spans(state, r.length, r.mpos, stk, carry);
    UseSources(spans, sources);
    const auto shared = SharedSpans(state, Settled(r), base);
    if (shared.empty()) {
      size_t total = 0;
      for (const auto& span : spans) total += span.bytes;
      snapshot->bytes = SnapshotBytes(total);
      // Publish only a complete snapshot before decode or a following request can overwrite its source: the copy waits.
      CopySnapshotSpans(spans, snapshot->bytes, true);
      return snapshot;
    }
    const auto parts = SharedParts(spans, shared, base.snapshot->bytes);
    std::vector<SnapshotRange> copies;
    snapshot->bytes = SnapshotBytes::Compose(parts, copies);
    CopySnapshotRanges(copies, snapshot->bytes, true);
    return snapshot;
  }
  // the full blocks of a slot tail that a direct disk write may read from the device later.
  struct LazyPlan {
    std::vector<StreamRange> intervals;  // snapshot byte ranges (lane 0 blocks below the settled rows), merged
    uint64_t bytes = 0;                   // their total
    size_t rows = 0;                      // the rows that they cover: a slot write below it ends the plan
  };
  // The plan for a slot whose rows [0, Settled) stay as they are (a resumed Release). `head` and `tail` are the disk's
  // block geometry (StateDiskOptions). Empty when the geometry gives no full block.
  static LazyPlan PlanLazy(const SequenceState& state, const ConversationResume& r, size_t block_rows, uint64_t head,
                           uint64_t tail) {
    LazyPlan plan;
    SnapshotGeometry geometry;
    const auto layout = Layout(state);  // the geometry holds a view of it
    geometry.layout = layout;
    geometry.rows = r.length;
    geometry.mpos = size_t(std::max(r.mpos, 0));
    geometry.head = head;
    geometry.tail = tail;
    geometry.kvl = StateKvLayout(state);
    geometry.qsa_pool_bf16 = StatePoolBf16(state);
    for (const auto& span : Spans(state, r.length, r.mpos, nullptr, nullptr)) geometry.total += span.bytes;
    const size_t settled = Settled(r);
    plan.intervals = LazyIntervals(geometry, block_rows, settled);
    plan.bytes = LazyBytesOf(plan.intervals);
    if (plan.bytes) plan.rows = settled / block_rows * block_rows;
    return plan;
  }
  // A save whose `plan` ranges stay on the device: the snapshot reads them through `source` when a user walks it. The
  // rest is copied now (the copy waits for the stream, so the rows that the lazy reads see are final). No base.
  static std::shared_ptr<const ConversationSnapshot> SaveLazy(Engine& e, const SequenceState& state,
      const ConversationResume& r, float* stk, float* carry, const LazyPlan& plan,
      const std::shared_ptr<LazySource>& source, bool shadow = false) {
    Validate(e, state, r, state.hist.size(), stk, carry);
    auto snapshot = std::make_shared<ConversationSnapshot>();
    snapshot->hist.assign(state.hist.begin(), state.hist.end());
    snapshot->retained = state.retained;
    snapshot->resume = r;
    snapshot->qsa_layout = Layout(state);
    snapshot->qsa_pool_bf16 = StatePoolBf16(state);
    snapshot->kv_layout = StateKvLayout(state);
    const auto spans = Spans(state, r.length, r.mpos, stk, carry);
    const auto parts = SplitLazyParts(spans, plan.intervals, source);
    // Shadow mode (CRUCIBLE_LAZY_SHADOW, soaks): the eager copy of the lazy rows, as the old path took it. LazySource compares
    // each piece that the writer reads with it.
    if (shadow)
      for (const auto& part : parts)
        if (part.lazy) source->AddShadow(part.device, DeviceShadowCopy(part.device, part.bytes));
    std::vector<SnapshotRange> copies;
    snapshot->bytes = SnapshotBytes::Compose(parts, copies);
    CopySnapshotRanges(copies, snapshot->bytes, true);
    return snapshot;
  }
  // Part B: the trunk blocks [0, blocks) of a save of `length` rows, as snapshot ranges (the
  // ranges that StateDisk::SpillDerived takes from the base state). Empty when the geometry gives no full block.
  static std::vector<StreamRange> DerivedIntervals(const SequenceState& state, const ConversationResume& r, size_t block_rows,
                                                   uint64_t head, uint64_t tail, size_t blocks) {
    SnapshotGeometry geometry;
    const auto layout = Layout(state);  // the geometry holds a view of it
    geometry.layout = layout;
    geometry.rows = r.length;
    geometry.mpos = size_t(std::max(r.mpos, 0));
    geometry.head = head;
    geometry.tail = tail;
    geometry.kvl = StateKvLayout(state);
    geometry.qsa_pool_bf16 = StatePoolBf16(state);
    for (const auto& span : Spans(state, r.length, r.mpos, nullptr, nullptr)) geometry.total += span.bytes;
    return LazyIntervals(geometry, block_rows, blocks * block_rows);
  }
  // SaveAt's spans with `sources`, where a source may also lie inside a span (the open pool block of a point off the
  // 128-row grid, slot_checkpoint_io.h): the span splits there, and the source gives the bytes that the span holds of it.
  static std::vector<DeviceSpan> SplitAtSources(const std::vector<DeviceSpan>& spans, std::span<const SpanSource> sources) {
    std::vector<DeviceSpan> out;
    for (const auto& span : spans) {
      const auto* base = static_cast<const uint8_t*>(span.pointer);
      std::vector<const SpanSource*> inside;
      for (const auto& source : sources) {
        const auto* live = static_cast<const uint8_t*>(source.live);
        if (live >= base && live < base + span.bytes) inside.push_back(&source);
      }
      std::sort(inside.begin(), inside.end(), [](const SpanSource* a, const SpanSource* b) { return a->live < b->live; });
      size_t done = 0;
      for (const SpanSource* source : inside) {
        const size_t at = size_t(static_cast<const uint8_t*>(source->live) - base);
        if (at < done) throw std::logic_error("snapshot span sources overlap");
        if (at > done) out.push_back({base + done, at - done});
        const size_t bytes = std::min(source->bytes, span.bytes - at);
        out.push_back({source->source, bytes});
        done = at + bytes;
      }
      if (done < span.bytes) out.push_back({base + done, span.bytes - done});
    }
    return out;
  }
  // Part B: a save of the first `hist.size()` rows for a derived disk state. The `derived` ranges stay on the device
  // behind `source` (the disk writer takes those blocks from the base state and never reads them); `sources` give the
  // bytes at the point (SlotCheckpointIO::SaveDerived). The rest is copied now.
  static std::shared_ptr<const ConversationSnapshot> SaveDerivedAt(Engine& e, const SequenceState& state,
      const ConversationResume& r, float* stk, float* carry, std::span<const int> hist, const RetainedPrefix& retained,
      std::span<const SpanSource> sources, std::span<const StreamRange> derived, const std::shared_ptr<LazySource>& source) {
    Validate(e, state, r, hist.size(), stk, carry);
    auto snapshot = std::make_shared<ConversationSnapshot>();
    snapshot->hist.assign(hist.begin(), hist.end());
    snapshot->retained = retained;
    snapshot->resume = r;
    snapshot->qsa_layout = Layout(state);
    snapshot->qsa_pool_bf16 = StatePoolBf16(state);
    snapshot->kv_layout = StateKvLayout(state);
    const auto spans = SplitAtSources(Spans(state, r.length, r.mpos, stk, carry), sources);
    const auto parts = SplitLazyParts(spans, derived, source);
    std::vector<SnapshotRange> copies;
    snapshot->bytes = SnapshotBytes::Compose(parts, copies);
    CopySnapshotRanges(copies, snapshot->bytes, true);
    return snapshot;
  }
 private:
  struct MtpPiecePatch {
    size_t piece_index;
    int field;
    size_t offset;
  };
  struct RestorePlan {
    std::vector<SnapshotPiece> pieces;
    std::vector<MtpPiecePatch> mtp_patches;
    std::vector<crucible::PagedQsaLayerOffsets> paged_layers;
    bool need_mtp = false;
  };

  static bool ValidateRestoreLayout(const SequenceState& state, const ConversationSnapshot& snapshot) {
    const bool mtp = std::any_of(snapshot.qsa_layout.begin(), snapshot.qsa_layout.end(),
                                 [](const auto& item) { return item.first == kLayers; });
    auto trunk_layout = snapshot.qsa_layout;
    std::erase_if(trunk_layout, [](const auto& item) { return item.first == kLayers; });
    if (trunk_layout != Layout(state, false) || (snapshot.resume.mpos > 0 && !mtp))
      throw std::runtime_error("snapshot cache layout or MTP presence changed");
    if (mtp) {
      auto expected = Layout(state, false);
      expected.emplace_back(kLayers, state.compact_state ? kQsaRawSlots : 0);
      std::sort(expected.begin(), expected.end());
      if (expected != snapshot.qsa_layout) throw std::runtime_error("snapshot raw cache layout changed");
    }
    if (snapshot.qsa_pool_bf16 != StatePoolBf16(state))
      throw std::runtime_error("snapshot QSA pool format changed");
    if (snapshot.kv_layout != StateKvLayout(state))
      throw std::runtime_error("snapshot QSA KV layout changed");
    return mtp;
  }

  // Plans every snapshot copy piece and verifies total byte size before EnsureMtpCache or state.Reset().
  // When MTP is absent on `state`, records placeholder piece indices patched right after EnsureMtpCache.
  static RestorePlan PlanRestore(const SequenceState& state, const ConversationSnapshot& snapshot,
                                 float* stk, float* carry, bool mtp, bool paged) {
    RestorePlan plan;
    plan.need_mtp = mtp && !state.qc.contains(kLayers);
    struct PlannedRange {
      const void* device = nullptr;
      size_t bytes = 0;
      size_t offset = 0;
      int mtp_field = -1;  // -1: concrete pointer in `device`; 0..3: k/v/ik_raw/ik_pool after EnsureMtpCache
    };
    std::vector<PlannedRange> ranges;
    size_t offset = 0;
    const auto add_dev = [&](const void* p, size_t bytes) {
      if (!bytes) return;
      ranges.push_back({p, bytes, offset, -1});
      offset += bytes;
    };
    const auto add_pending_mtp = [&]() {
      const auto sizes = QsaSnapshotSpans(StateKvLayout(state), state.compact_state ? kQsaRawSlots : 0,
                                          size_t(snapshot.resume.mpos), StatePoolBf16(state));
      for (int field = 0; field < 4; ++field) {
        if (!sizes[size_t(field)].bytes) continue;
        ranges.push_back({nullptr, sizes[size_t(field)].bytes, offset, field});
        offset += sizes[size_t(field)].bytes;
      }
    };
    for (const auto& span : state.FixedSpans()) add_dev(span.pointer, span.bytes);
    bool mtp_emitted = !plan.need_mtp;
    for (const auto& [l, c] : state.qc) {
      if (!mtp_emitted && l > kLayers) {
        add_pending_mtp();
        mtp_emitted = true;
      }
      if (l == kLayers && !mtp) continue;
      const size_t length = l == kLayers ? size_t(snapshot.resume.mpos) : snapshot.hist.size();
      const auto sizes = QsaSnapshotSpans(CacheKvLayout(c), c.raw_slots, length, CachePoolBf16(c));
      if (paged && l < kLayers && c.k == nullptr) {
        crucible::PagedQsaLayerOffsets lo;
        lo.k_off = offset;
        offset += sizes[0].bytes;
        lo.v_off = offset;
        offset += sizes[1].bytes;
        add_dev(c.ik_raw, sizes[2].bytes);
        lo.pool_off = offset;
        offset += sizes[3].bytes;
        plan.paged_layers.push_back(lo);
      } else {
        add_dev(c.k, sizes[0].bytes);
        add_dev(c.v, sizes[1].bytes);
        add_dev(c.ik_raw, sizes[2].bytes);
        add_dev(c.ik_pool, sizes[3].bytes);
      }
    }
    if (!mtp_emitted) add_pending_mtp();
    add_dev(stk, sizeof(float) * (kMaxRows + 1) * kWide);
    add_dev(carry, sizeof(float) * kWide);
    if (offset != snapshot.bytes.size()) throw std::runtime_error("snapshot state layout changed");

    for (const auto& range : ranges) {
      snapshot.bytes.ForEachPiece(
          range.offset, range.bytes, [&](const SnapshotChunk& chunk, size_t inside, size_t count, size_t at) {
            if (range.mtp_field >= 0) {
              plan.mtp_patches.push_back({plan.pieces.size(), range.mtp_field, at});
              plan.pieces.push_back({chunk.device + inside, nullptr, count});
            } else {
              auto* device = static_cast<uint8_t*>(const_cast<void*>(range.device)) + at;
              plan.pieces.push_back({chunk.device + inside, device, count});
            }
          });
    }
    ReserveSnapshotPieceTable(plan.pieces.size());
    return plan;
  }

  static void PatchMtpPieces(const SequenceState& state, std::vector<SnapshotPiece>& pieces,
                             std::span<const MtpPiecePatch> patches) {
    if (patches.empty()) return;
    const auto& c = state.qc.at(kLayers);
    void* const ptrs[4] = {c.k, c.v, c.ik_raw, c.ik_pool};
    for (const auto& patch : patches)
      pieces[patch.piece_index].dst = static_cast<uint8_t*>(ptrs[patch.field]) + patch.offset;
  }

  static PinnedVector<float> StageLogits(const std::vector<float>& src) {
    PinnedVector<float> staged;
    if (!src.empty()) staged.assign(src.begin(), src.end());
    return staged;
  }

  static void ApplyRestoredState(Engine& e, SequenceState& state, std::vector<int> hist,
                                 const RetainedPrefix& retained, const PinnedVector<float>& logits) {
    static_assert(std::is_nothrow_move_assignable_v<std::vector<int>>);
    state.gdn_lazy = true;  // the saved GDN state may hold a lazy scale
    [](auto& s) {
      if constexpr (requires { s.gdn_bf16; }) s.gdn_bf16 = false;
      if constexpr (requires { s.gdn_bf16_unknown; }) s.gdn_bf16_unknown = true;
    }(state);
    state.hist = std::move(hist);
    state.retained = retained;
    e.overlap_logits_.Clear();
    e.head_screen_ws_.active = false;
    e.head_screen_plan_ = nullptr;
    if (!logits.empty()) {
      HIP_OK(hipMemcpy(e.logits_, logits.data(), sizeof(float) * kVocab, hipMemcpyHostToDevice));
    }
  }

 public:
  static ConversationResume Restore(Engine& e, SequenceState& state, const ConversationSnapshot& snapshot,
                                    float* stk, float* carry) {
    static_assert(std::is_nothrow_move_constructible_v<ConversationResume>);
    Validate(e, state, snapshot.resume, snapshot.hist.size(), stk, carry, false);
    const bool mtp = ValidateRestoreLayout(state, snapshot);
    auto plan = PlanRestore(state, snapshot, stk, carry, mtp, /*paged=*/false);
    // Pre-allocate all host state and pinned staging before EnsureMtpCache or any device write.
    std::vector<int> hist(snapshot.hist);
    ConversationResume resume(snapshot.resume);
    const PinnedVector<float> logits = StageLogits(snapshot.resume.logits);

    if (plan.need_mtp) {
      e.EnsureMtpCache(state, 0);
      PatchMtpPieces(state, plan.pieces, plan.mtp_patches);
    }
    state.Reset();
    CopySnapshotPieces(plan.pieces, /*to_host=*/false);
    ApplyRestoredState(e, state, std::move(hist), snapshot.retained, logits);
    // RunGen rebuilds the request's proposal head before restore. Another request's
    // observed suffix must not change proposal probabilities or mapping ownership.
    return resume;
  }
  // Restore's MTP step for a slot write with no snapshot (SlotCheckpointIO::CopyTo): Engine::EnsureMtpCache is
  // private, and this struct is its friend.
  static void EnsureMtpCache(Engine& e, SequenceState& state) {
    if (!state.qc.contains(kLayers)) e.EnsureMtpCache(state, 0);
  }
  // Paged-KV PD export: serializes FixedSpans, trunk ik_raw, optional MTP layer, stk/carry via GPU copy
  // and scatters 64-token trunk QSA pages from `kv_pool` into the wire-compatible ConversationSnapshot format.
  // Single-threaded on the engine loop (default HIP stream).
  template <class KvPool>
  static std::shared_ptr<const ConversationSnapshot> SavePaged(Engine& e, const SequenceState& state, KvPool& kv_pool,
                                                               int slot, const ConversationResume& r, float* stk,
                                                               float* carry) {
    Validate(e, state, r, state.hist.size(), stk, carry);
    auto snapshot = std::make_shared<ConversationSnapshot>();
    snapshot->hist = state.hist;
    snapshot->retained = state.retained;
    snapshot->resume = r;
    snapshot->qsa_layout = Layout(state);
    snapshot->qsa_pool_bf16 = StatePoolBf16(state);
    snapshot->kv_layout = StateKvLayout(state);

    std::vector<SnapshotRange> ranges;
    std::vector<crucible::PagedQsaLayerOffsets> paged_layers;
    size_t offset = 0;
    const auto add_dev = [&](const void* p, size_t bytes) {
      if (!bytes) return;
      ranges.push_back({p, bytes, offset});
      offset += bytes;
    };
    for (const auto& span : state.FixedSpans()) add_dev(span.pointer, span.bytes);
    for (const auto& [l, c] : state.qc) {
      const size_t length = l == kLayers ? size_t(r.mpos) : r.length;
      const auto sizes = QsaSnapshotSpans(CacheKvLayout(c), c.raw_slots, length, CachePoolBf16(c));
      if (l < kLayers && c.k == nullptr) {
        crucible::PagedQsaLayerOffsets lo;
        lo.k_off = offset;
        offset += sizes[0].bytes;
        lo.v_off = offset;
        offset += sizes[1].bytes;
        add_dev(c.ik_raw, sizes[2].bytes);
        lo.pool_off = offset;
        offset += sizes[3].bytes;
        paged_layers.push_back(lo);
      } else {
        add_dev(c.k, sizes[0].bytes);
        add_dev(c.v, sizes[1].bytes);
        add_dev(c.ik_raw, sizes[2].bytes);
        add_dev(c.ik_pool, sizes[3].bytes);
      }
    }
    add_dev(stk, sizeof(float) * (kMaxRows + 1) * kWide);
    add_dev(carry, sizeof(float) * kWide);

    snapshot->bytes = SnapshotBytes(offset);
    CopySnapshotRanges(ranges, snapshot->bytes, /*to_host=*/true);

    if (!paged_layers.empty() && r.length > 0) {
      const auto pages = kv_pool.SlotPages(slot);
      const size_t num_pages = (r.length + 63u) / 64u;
      if (pages.size() < num_pages) {
        throw std::runtime_error("SavePaged: slot page table shorter than prompt length");
      }
      const auto layout = crucible::PagedQsaLayout::Make(static_cast<int>(paged_layers.size()), StateKvLayout(state),
                                                         StatePoolBf16(state), kIdxDim);
      if (kv_pool.PagePayloadBytes() != layout.page_payload_bytes) {
        throw std::runtime_error("SavePaged: KV pool page payload size mismatch");
      }
      std::vector<uint8_t> page_buf(layout.page_payload_bytes);
      for (size_t p = 0; p < num_pages; ++p) {
        kv_pool.ExtractPage(pages[p], page_buf.data());
        crucible::ScatterPagedQsaPageToSnapshot(layout, p, r.length, paged_layers, page_buf.data(), snapshot->bytes);
      }
      crucible::ZeroTrailingHalfTileInSnapshot(layout, num_pages, paged_layers, snapshot->bytes);
    }
    return snapshot;
  }

  // Paged-KV PD import: restores FixedSpans, trunk ik_raw, optional MTP layer, stk/carry via GPU copy
  // and gathers 64-token trunk QSA pages from `snapshot` into `kv_pool` on the engine loop (default HIP stream).
  template <class KvPool>
  static ConversationResume RestorePaged(Engine& e, SequenceState& state, KvPool& kv_pool, int slot,
                                         const ConversationSnapshot& snapshot, float* stk, float* carry) {
    static_assert(std::is_nothrow_move_constructible_v<ConversationResume>);
    Validate(e, state, snapshot.resume, snapshot.hist.size(), stk, carry, false);
    const bool mtp = ValidateRestoreLayout(state, snapshot);
    auto plan = PlanRestore(state, snapshot, stk, carry, mtp, /*paged=*/true);

    const bool has_paged_rows = !plan.paged_layers.empty() && !snapshot.hist.empty();
    const size_t n = snapshot.hist.size();
    const size_t num_pages = has_paged_rows ? (n + 63u) / 64u : 0;
    std::vector<int32_t> pages;
    crucible::PagedQsaLayout layout{};
    std::vector<uint8_t> page_buf;
    if (has_paged_rows) {
      pages = kv_pool.SlotPages(slot);
      if (pages.size() < num_pages) {
        throw std::runtime_error("RestorePaged: slot page table shorter than snapshot length");
      }
      layout = crucible::PagedQsaLayout::Make(static_cast<int>(plan.paged_layers.size()), StateKvLayout(state),
                                              StatePoolBf16(state), kIdxDim);
      if (kv_pool.PagePayloadBytes() != layout.page_payload_bytes) {
        throw std::runtime_error("RestorePaged: KV pool page payload size mismatch");
      }
      page_buf.resize(layout.page_payload_bytes);
    }
    // Pre-allocate all host state and pinned staging before EnsureMtpCache, state.Reset(), or kv_pool mutations.
    std::vector<int> hist(snapshot.hist);
    ConversationResume resume(snapshot.resume);
    const PinnedVector<float> logits = StageLogits(snapshot.resume.logits);

    if (plan.need_mtp) {
      e.EnsureMtpCache(state, 0);
      PatchMtpPieces(state, plan.pieces, plan.mtp_patches);
    }
    state.Reset();
    CopySnapshotPieces(plan.pieces, /*to_host=*/false);

    if (has_paged_rows) {
      for (size_t p = 0; p < num_pages; ++p) {
        crucible::GatherSnapshotToPagedQsaPage(layout, p, n, plan.paged_layers, snapshot.bytes, page_buf.data());
        kv_pool.RestorePage(pages[p], page_buf.data());
      }
      kv_pool.Synchronize();
      if constexpr (requires { kv_pool.PromotePdRestoredSlot(slot); }) {
        kv_pool.PromotePdRestoredSlot(slot);
      }
      kv_pool.CanonicalizeCompleted(slot, n);
      kv_pool.PrepareSlotForDecode(slot);
    }

    ApplyRestoredState(e, state, std::move(hist), snapshot.retained, logits);
    if (has_paged_rows && (n % 64u) == 0) {
      if constexpr (requires { kv_pool.SaveRecurrentCheckpointAt(slot, n); }) {
        kv_pool.SaveRecurrentCheckpointAt(slot, n);
      }
    }
    return resume;
  }
};
