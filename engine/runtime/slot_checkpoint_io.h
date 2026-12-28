// Included after Engine, as conversation_snapshot.h. Device copies for in-slot checkpoints (slot_checkpoints.h).
//
// After position p a stream changes only its fixed-size state and, per QSA layer, the compact raw ring and the pool
// block that holds p (rows up to p - 1 can share a four-row pool group with later rows). Every other row below p is
// written once. So these spans at p, with the rows that the slot keeps, are the bytes that a full snapshot at p
// restores: ConversationStateIO::Spans writes the same raw ring and the same pool floats up to the block of p.
#pragma once
#include <array>
#include <span>
#include "conversation_snapshot.h"
#include "slot_checkpoints.h"

struct SlotCheckpointIO {
  static constexpr size_t kPoolBlockElems = kQsaPoolTileElems;  // 4096 pool elements per 128 positions
  // The trunk's QSA layers only: a tail and a checkpoint hold target state; a speculative request warms its MTP rows
  // again after either restore.
  static std::vector<DeviceSpan> Spans(const SequenceState& state, size_t position) {
    std::vector<DeviceSpan> spans = state.FixedSpans();
    for (const auto& [layer, cache] : state.qc) {
      if (layer == kLayers) continue;
      if (cache.raw_slots) spans.push_back({cache.ik_raw, size_t(cache.raw_slots) * kQsaRawDim * sizeof(float)});
      if (position % 128) {
        const bool bf16 = ConversationStateIO::CachePoolBf16(cache);
        spans.push_back({QsaPoolTilePtr(cache.ik_pool, position / 128, bf16), QsaPoolTileBytes(bf16)});
      }
    }
    return spans;
  }
  // The largest checkpoint of a stream (a position inside a pool block).
  static size_t Bytes(const SequenceState& state) {
    size_t bytes = 0;
    for (const auto& span : Spans(state, 1)) bytes += span.bytes;
    return bytes;
  }
  // Upper bound including dynamically borrowed pooled loop layers that may attach after startup.
  static size_t MaxBytes(const SequenceState& state, int extra_gdn, int extra_qsa) {
    size_t bytes = Bytes(state);
    if (extra_gdn > 0) {
      const size_t pend = [](const auto& s) -> size_t {
        using S = std::decay_t<decltype(s)>;
        if constexpr (requires { S::PendBytes(); }) return S::PendBytes();
        return sizeof(float) * 48 * 8 * 258;
      }(state);
      bytes += size_t(extra_gdn) * (kGdnStateBytes + kGdnHistBytes + pend);
    }
    if (extra_qsa > 0) {
      const bool compact = [](const auto& s) -> bool {
        if constexpr (requires { s.compact_state; }) return s.compact_state;
        return false;
      }(state);
      const bool pool_bf16 = [](const auto& s) -> bool {
        if constexpr (requires { s.qsa_pool_bf16; }) return s.qsa_pool_bf16;
        return kQsaPoolBf16;
      }(state);
      const size_t raw = compact ? size_t(kQsaRawSlots) * kQsaRawDim * sizeof(float) : 0;
      bytes += size_t(extra_qsa) * (raw + QsaPoolTileBytes(pool_bf16));
    }
    return bytes;
  }
  // One device buffer per checkpoint. Copies run on the null stream, in order with the forwards around them.
  struct Buffer {
    uint8_t* device = nullptr;
    size_t bytes = 0, position = 0;  // the spans' layout depends on the position
    size_t tail = 0;                 // bytes after the spans that Save never writes (fix A: the MTP carry)
    size_t saved_bytes = 0;          // total bytes written by Save for Restore bounds validation
    bool pool_bf16 = kQsaPoolBf16;   // QSA ik_pool precision saved into this buffer
    int kv_layout = kQsaKvLayoutFp16; // QSA K/V layout saved into this buffer
    crucible::RetainedPrefix retained;
    explicit Buffer(size_t size, size_t tail_bytes = 0) : bytes(size), tail(tail_bytes) {
      if (tail > size) throw std::invalid_argument("slot checkpoint tail is larger than its buffer");
      HIP_OK(hipMalloc(&device, size));
#if CRUCIBLE_DEBUG_NONFINITE & 2
      try {
        HIP_OK(hipMemset(device, 0xFF, size));  // a restore must read only bytes that Save wrote
      } catch (...) {
        HIP_OK_CLEANUP(hipFree(device));
        device = nullptr;
        throw;
      }
#endif
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (device) HIP_OK_CLEANUP(hipFree(device)); }
  };
  static void Save(const SequenceState& state, Buffer& buffer) {
    // Invalidate the old image before the first write, including a same-position overwrite.
    buffer.saved_bytes = 0;
    size_t offset = 0;
    for (const auto& span : Spans(state, state.hist.size())) {
      if (span.bytes > buffer.bytes - buffer.tail - offset) throw std::logic_error("slot checkpoint buffer is too small");
      HIP_OK(hipMemcpyAsync(buffer.device + offset, span.pointer, span.bytes, hipMemcpyDeviceToDevice, 0));
      offset += span.bytes;
    }
    buffer.retained = state.retained;
    buffer.position = state.hist.size();
    buffer.saved_bytes = offset;
    buffer.pool_bf16 = ConversationStateIO::StatePoolBf16(state);
    buffer.kv_layout = ConversationStateIO::StateKvLayout(state);
  }
  // The stream must still hold every row below the checkpoint: the session drops a slot's checkpoints when a reset
  // or a host restore writes the slot (SlotCheckpoints::Keep).
  static void Restore(SequenceState& state, const Buffer& buffer, const crucible::SlotCheckpoint& point) {
    const size_t length = point.hist.size();
    if (buffer.position != length || state.hist.size() < length ||
        !std::equal(point.hist.begin(), point.hist.end(), state.hist.begin()))
      throw std::logic_error("slot checkpoint rows are no longer on the slot");
    const auto spans = CheckedSpans(state, buffer, length);
    std::vector<int> hist(point.hist);
    ApplyRestoredSpans(state, buffer, spans, std::move(hist));
  }
  // the host snapshot of a Frontier point while the stream holds later rows.
  // The buffer holds Spans(state, length) as Save copied them; the rows below the point are the stream's own, written
  // once. So these are the bytes that ConversationStateIO::Save wrote at the point with target state (`r`: mpos 0).
  // `E`: the engine (a template here: this runtime header names no serve-level type).
  template <class E>
  static std::shared_ptr<const ConversationSnapshot> SaveFrom(E& e, const SequenceState& state,
      const Buffer& buffer, const crucible::SlotCheckpoint& point, const ConversationResume& r, float* stk,
      float* carry, const SaveBase& base = {}) {
    const auto sources = Sources(state, buffer, point, r);
    return ConversationStateIO::SaveAt(e, state, r, stk, carry, base, point.hist, buffer.retained, sources);
  }
  // Part B: the host snapshot of a general point (End, Pre or Grid, target state, no pending
  // rows) for a derived disk state. The fixed state, the raw rings and the open pool block come from the buffer (any
  // position: the pool block of the point splits its span); the rows below the point are the stream's own. The trunk
  // blocks in `derived` stay on the device behind a source that never reads (StateDisk::SpillDerived takes them from the
  // released tail), so only the rest is copied.
  template <class E>
  static std::shared_ptr<const ConversationSnapshot> SaveDerived(E& e, const SequenceState& state, const Buffer& buffer,
      const crucible::SlotCheckpoint& point, const ConversationResume& r, float* stk, float* carry,
      std::span<const crucible::StreamRange> derived) {
    const size_t length = point.hist.size();
    if (buffer.position != length || r.length != length || r.mpos != 0 || r.have_carry || point.replay != 0 ||
        state.hist.size() < length || !std::equal(point.hist.begin(), point.hist.end(), state.hist.begin()))
      throw std::logic_error("slot fork point needs a point whose rows are still on the slot");
    std::vector<ConversationStateIO::SpanSource> sources;
    size_t offset = 0;
    for (const auto& span : CheckedSpans(state, buffer, length)) {
      sources.push_back({span.pointer, buffer.device + offset, span.bytes});
      offset += span.bytes;
    }
    // A source that throws: a read of a derived range would be a fault of the writer (the write is refused as lost).
    auto never = std::make_shared<crucible::LazySource>([](const void*, void*, size_t) { throw crucible::SnapshotLost(); }, 0);
    never->Invalidate();
    return ConversationStateIO::SaveDerivedAt(e, state, r, stk, carry, point.hist, buffer.retained, sources, derived, never);
  }
  // fc-d2d: the frontier copy without a host stage. A host snapshot
  // needs cache room, and with host-only session tails in the budget there was none (refused, a full prefill). This
  // writes the device bytes that SaveFrom and then ConversationStateIO::Restore write to `target`, in the same order:
  // the source spans are SaveAt's with SaveFrom's sources (the fixed state and the compact rings from the checkpoint
  // buffer, the rows below the point from the donor), the destination spans are Restore's, and the steps are
  // Restore's (EnsureMtpCache, Reset, the span copies, hist, retained). Target state has no logits and no MTP rows.
  // The span pairs are the bytes of one snapshot, so the pair with one pointer (the shared stack pair) is a copy to
  // itself and is skipped. Every check and every host allocation comes before the first write to the target.
  template <class E>
  static void CopyTo(E& e, const SequenceState& donor, const Buffer& buffer, const crucible::SlotCheckpoint& point,
                     const ConversationResume& r, float* stk, float* carry, SequenceState& target) {
    if (&target == &donor) throw std::logic_error("slot frontier copy needs a target slot that is not the donor");
    const size_t length = point.hist.size();
    const auto sources = Sources(donor, buffer, point, r);
    if (!r.logits.empty()) throw std::logic_error("slot frontier copy needs target state with no logits");
    ConversationStateIO::Validate(e, donor, r, length, stk, carry);
    ConversationStateIO::Validate(e, target, r, length, stk, carry, false);
    auto spans = ConversationStateIO::Spans(donor, length, r.mpos, stk, carry);
    ConversationStateIO::UseSources(spans, sources);
    // Restore's layout rules, with the donor's layout as the snapshot's.
    if (ConversationStateIO::StatePoolBf16(donor) != ConversationStateIO::StatePoolBf16(target) ||
        buffer.pool_bf16 != ConversationStateIO::StatePoolBf16(target) ||
        ConversationStateIO::StateKvLayout(donor) != ConversationStateIO::StateKvLayout(target) ||
        buffer.kv_layout != ConversationStateIO::StateKvLayout(target))
      throw std::runtime_error("snapshot cache layout changed");
    const auto layout = ConversationStateIO::Layout(donor);
    const bool mtp = donor.qc.contains(kLayers);
    auto trunk = layout;
    std::erase_if(trunk, [](const auto& item) { return item.first == kLayers; });
    if (trunk != ConversationStateIO::Layout(target, false))
      throw std::runtime_error("snapshot cache layout or MTP presence changed");
    if (mtp) {
      auto expected = ConversationStateIO::Layout(target, false);
      expected.emplace_back(kLayers, target.compact_state ? kQsaRawSlots : 0);
      std::sort(expected.begin(), expected.end());
      if (expected != layout) throw std::runtime_error("snapshot raw cache layout changed");
    }
    // With mpos 0 the MTP layer has no span, so these are Restore's spans also before EnsureMtpCache.
    const auto destinations = ConversationStateIO::Spans(target, length, r.mpos, stk, carry, mtp);
    bool same = destinations.size() == spans.size();
    for (size_t i = 0; same && i < spans.size(); ++i) same = destinations[i].bytes == spans[i].bytes;
    if (!same) throw std::runtime_error("snapshot state layout changed");
    std::vector<int> hist(point.hist);
    if (mtp) ConversationStateIO::EnsureMtpCache(e, target);
    target.Reset();
    for (size_t i = 0; i < spans.size(); ++i)
      if (destinations[i].pointer != spans[i].pointer)
        HIP_OK(hipMemcpyAsync(const_cast<void*>(destinations[i].pointer), spans[i].pointer, spans[i].bytes,
                              hipMemcpyDeviceToDevice, 0));
    // As Restore: the target's state is complete when the open goes on.
    HIP_OK(hipStreamSynchronize(0));
    target.gdn_lazy = true;
    [](auto& s) {
      if constexpr (requires { s.gdn_bf16; }) s.gdn_bf16 = false;
      if constexpr (requires { s.gdn_bf16_unknown; }) s.gdn_bf16_unknown = true;
    }(target);
    target.hist = std::move(hist);
    target.retained = buffer.retained;
  }

  // Header point: `target` takes the state of Pre or End checkpoint `point` of another
  // stream (`donor`, which may be busy), at any multiple of 4 rows. The donor keeps every row below the point, and `buffer`
  // holds the fixed state, the compact raw ring and the pool block of the point (Save). So the target gets the rows below
  // the point from the donor (the bytes of a snapshot at the point: K, V, raw rows, pool groups), then Restore writes the
  // buffer over it, as a restore into the donor's own slot does. The pool block that holds the point comes from the buffer
  // because the donor wrote later rows into it. Trunk QSA layers only; a speculative request warms its MTP rows again.
  // Every check comes before the first write to the target.
  static void CopyPointTo(const SequenceState& donor, const Buffer& buffer, const crucible::SlotCheckpoint& point,
                          SequenceState& target) {
    if (&target == &donor) throw std::logic_error("header point copy needs a target slot that is not the donor");
    const size_t length = point.hist.size();
    if (!length || buffer.position != length || donor.hist.size() < length ||
        !std::equal(point.hist.begin(), point.hist.end(), donor.hist.begin()))
      throw std::logic_error("header point rows are no longer on the donor slot");
    const int target_rows = [](const auto& s) {
      if constexpr (requires { s.borrowed_loop_ctx; }) {
        if (s.borrowed_loop_ctx > 0) return std::min(s.capacity, s.borrowed_loop_ctx);
      }
      return s.capacity;
    }(target);
    if (length > size_t(target_rows)) throw std::runtime_error("header point copy target has too few rows");
    if (ConversationStateIO::Layout(donor, false) != ConversationStateIO::Layout(target, false))
      throw std::runtime_error("snapshot cache layout changed");
    if (ConversationStateIO::StatePoolBf16(donor) != ConversationStateIO::StatePoolBf16(target) ||
        buffer.pool_bf16 != ConversationStateIO::StatePoolBf16(target) ||
        ConversationStateIO::StateKvLayout(donor) != ConversationStateIO::StateKvLayout(target) ||
        buffer.kv_layout != ConversationStateIO::StateKvLayout(target))
      throw std::runtime_error("snapshot cache layout changed");
    // Validate and pre-allocate every host buffer before the first device copy writes target.
    const auto restore_spans = CheckedSpans(target, buffer, length);
    std::vector<std::pair<const void*, void*>> rows;
    std::vector<size_t> sizes;
    for (const auto& [layer, cache] : donor.qc) {
      if (layer == kLayers) continue;
      const auto& other = target.qc.at(layer);
      const bool donor_bf16 = ConversationStateIO::CachePoolBf16(cache);
      const int donor_kvl = ConversationStateIO::CacheKvLayout(cache);
      if (donor_bf16 != ConversationStateIO::CachePoolBf16(other) ||
          donor_kvl != ConversationStateIO::CacheKvLayout(other))
        throw std::runtime_error("snapshot cache layout changed");
      const auto spans = QsaSnapshotSpans(donor_kvl, cache.raw_slots, length, donor_bf16);
      const std::array<std::pair<const void*, void*>, 4> pairs{{{cache.k, other.k}, {cache.v, other.v},
                                                                   {cache.ik_raw, other.ik_raw}, {cache.ik_pool, other.ik_pool}}};
      for (size_t i = 0; i < 4; ++i)
        if (spans[i].bytes) rows.push_back(pairs[i]), sizes.push_back(spans[i].bytes);
    }
    std::vector<int> hist(point.hist);
    for (size_t i = 0; i < rows.size(); ++i)
      HIP_OK(hipMemcpyAsync(rows[i].second, rows[i].first, sizes[i], hipMemcpyDeviceToDevice, 0));
    ApplyRestoredSpans(target, buffer, restore_spans, std::move(hist));
    HIP_OK(hipStreamSynchronize(0));
  }

 private:
  static void ApplyRestoredSpans(SequenceState& state, const Buffer& buffer, std::span<const DeviceSpan> spans,
                                 std::vector<int> hist) {
    size_t offset = 0;
    for (const auto& span : spans) {
      HIP_OK(hipMemcpyAsync(const_cast<void*>(span.pointer), buffer.device + offset, span.bytes,
                            hipMemcpyDeviceToDevice, 0));
      offset += span.bytes;
    }
    state.hist = std::move(hist);
    state.retained = buffer.retained;
    state.gdn_lazy = true;  // the saved GDN state may hold a lazy scale
    [](auto& s) {
      if constexpr (requires { s.gdn_bf16; }) s.gdn_bf16 = false;
      if constexpr (requires { s.gdn_bf16_unknown; }) s.gdn_bf16_unknown = true;
    }(state);
  }
  static std::vector<DeviceSpan> CheckedSpans(const SequenceState& state, const Buffer& buffer, size_t length) {
    if (buffer.pool_bf16 != ConversationStateIO::StatePoolBf16(state) ||
        buffer.kv_layout != ConversationStateIO::StateKvLayout(state))
      throw std::runtime_error("snapshot cache layout changed");
    if (!buffer.saved_bytes || buffer.saved_bytes > buffer.bytes - buffer.tail)
      throw std::runtime_error("incomplete slot checkpoint");
    auto spans = Spans(state, length);
    size_t remaining = buffer.saved_bytes;
    for (const auto& span : spans) {
      if (span.bytes > remaining) throw std::runtime_error("snapshot state layout changed");
      remaining -= span.bytes;
    }
    if (remaining) throw std::runtime_error("snapshot state layout changed");
    return spans;
  }
  // SaveFrom's rules and sources: a grid point with target state whose rows the stream still holds, and the spans of
  // Spans(state, length) that Save copied into the buffer.
  static std::vector<ConversationStateIO::SpanSource> Sources(const SequenceState& state, const Buffer& buffer,
      const crucible::SlotCheckpoint& point, const ConversationResume& r) {
    const size_t length = point.hist.size();
    if (buffer.position != length || r.length != length || r.mpos != 0 || r.have_carry || length % 128 ||
        state.hist.size() < length || !std::equal(point.hist.begin(), point.hist.end(), state.hist.begin()))
      throw std::logic_error("slot frontier copy needs a grid point whose rows are still on the slot");
    std::vector<ConversationStateIO::SpanSource> sources;
    size_t offset = 0;
    for (const auto& span : CheckedSpans(state, buffer, length)) {
      sources.push_back({span.pointer, buffer.device + offset, span.bytes});
      offset += span.bytes;
    }
    return sources;
  }
};
