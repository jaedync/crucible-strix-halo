// Only mutable sequence state belongs here. Weights and projection scratch stay shared.
#pragma once

#include <algorithm>
#include <map>
#include <vector>

#include "../model/flashnext/model.h"
#include "../model/flashnext/multimodal.h"
#include "../exl3/plans.h"
#include "retained_prefix.h"
#include "spec_span.h"
#include "../model/flashnext/fixed_state.h"
#include "addon_pipeline.h"
#include "rope_mode.h"

namespace crucible {
struct SequenceState {
  const int capacity;
  // Positions of the MTP cache (qc[kLayers]). A batch slot may hold fewer than `capacity` (MtpSlotRows).
  const int mtp_capacity;
  const bool compact_state;
  const bool qsa_pool_bf16;
  const int qsa_kv_layout;
  std::vector<int> hist;
  RetainedPrefix retained;
  std::map<int, QsaCache> qc;
  std::map<int, float*> gstate, ghist, gpend;
  // Extra loop layer IDs currently borrowed from Engine::loop_banks_ (non-owning; never hipFree'd here).
  std::vector<int> borrowed_qsa_layers;
  std::vector<int> borrowed_gdn_layers;
  int borrowed_loop_ctx = 0;
  // a bulk prefill or a restore may have left a GDN state in the lazy form (S and a per-head scale, see
  // engine/layers/kernels/prefill_gdn.h). The first small-row forward makes it S_true (Engine::MaterializeGdn).
  bool gdn_lazy = false;
  // Opt-in BF16 recurrent state (CRUCIBLE_GDN_STATE_BF16=1): true while gstate holds tight BF16 matrices.
  bool gdn_bf16 = false;
  // True after snapshot restore when gstate may hold either FP32 or BF16 (resolved by in-buffer tag on first use).
  bool gdn_bf16_unknown = false;
  float* ple_ring = nullptr;
  // Image request context (engine/model/flashnext/multimodal.h). Reset() keeps it: the request owner binds it before
  // the prompt and clears it when the request ends, so text requests always see a null table.
  struct ImageSpan { int offset, count; const uint16_t* embeds; };
  int* mrope = nullptr;  // device [capacity][4], allocated by the first image request
  bool mrope_on = false;
  std::vector<ImageSpan> image_spans;
  // The images whose embeddings this request needs, in prompt order (image_spans[i] belongs to vision_images[i]).
  // An image's embeddings exist from its first encoder slice until the prompt cursor passes its end, so a batch
  // slot holds only the images that overlap one prompt chunk (train13-audit L1).
  struct BoundImage { ImageInput image; uint16_t* embeds = nullptr; };
  std::vector<BoundImage> vision_images;
  size_t vision_next = 0;     // the first image whose encoder pass is not complete
  int vision_slice = 0;       // the next slice of vision_images[vision_next]
  float* vision_x = nullptr;  // the encoder residual stream of this request, while an image is in progress
  std::vector<uint8_t> vision_rgb;  // verified host pixels of vision_images[vision_next], read before its first slice
  const int* Mrope() const { return mrope_on ? mrope : nullptr; }
  // The RoPE mode (rope_mode.h): the process start mode at construction; only
  // Engine::SetStreamRope changes it, and only while hist is empty. Reset() keeps it.
  RopeMode rope_mode = RopeMode::Plain;

  // One layer's pending GDN rows: [kGdnHeads][pend rows][kPend]; 16 pend rows with a verify span (spec_span.h).
  static size_t PendBytes() { return sizeof(float) * kGdnHeads * SpecPendRows(SpecSpanRows()) * kPend; }
  static size_t FixedBytes() {
    return size_t(kLayers - kLayers / kQsaPeriod) * (kGdnStateBytes + kGdnHistBytes + PendBytes()) + kPleRingBytes;
  }
  static size_t FixedBytesWithExtra(int extra_gdn) {
    return FixedBytes() + size_t(extra_gdn > 0 ? extra_gdn : 0) * (kGdnStateBytes + kGdnHistBytes + PendBytes());
  }
  // The fixed-size buffers (fixed_state.h): every copy of a sequence's state visits this one list.
  std::vector<DeviceSpan> FixedSpans() const {
    std::vector<DeviceSpan> spans;
    VisitFixedState(*this, PendBytes(), [&](const void* pointer, size_t bytes) { spans.push_back({pointer, bytes}); });
    return spans;
  }
  static size_t Bytes(int ctx, bool compact = false, bool mtp = false, int mtp_rows = 0,
                      int extra_gdn = 0, int extra_qsa = 0, bool pool_bf16 = kQsaPoolBf16,
                      int kv_layout = kQsaKvLayoutFp16) {
    return FixedBytesWithExtra(extra_gdn) +
           QsaSequenceCacheBytes(ctx, compact, mtp, MtpCapacity(ctx, mtp_rows), extra_qsa, pool_bf16, kv_layout);
  }
  static size_t ServeBytes(int ctx, bool compact, int mtp_rows = 0, int extra_gdn = 0, int extra_qsa = 0,
                           bool pool_bf16 = kQsaPoolBf16, int kv_layout = kQsaKvLayoutFp16) {
    return FixedBytesWithExtra(extra_gdn) +
           ServeQsaCacheBytes(ctx, compact, MtpCapacity(ctx, mtp_rows), extra_qsa, pool_bf16, kv_layout);
  }
  // mtp_rows 0: the MTP cache holds the whole context.
  static int MtpCapacity(int ctx, int mtp_rows) { return mtp_rows > 0 ? std::min(ctx, mtp_rows) : ctx; }

  std::vector<DeviceSpan> Spans() const {
    const int ctx = capacity;
    std::vector<DeviceSpan> spans;
    for (const auto& [l, c] : qc) {
      const int rows = l == kLayers ? mtp_capacity : (l >= kAddonLoopStateBase && borrowed_loop_ctx > 0 ? borrowed_loop_ctx : ctx);
      const auto kv_desc = KvqLayoutDesc(c.kv_layout);
      spans.push_back({c.k, (size_t)rows * kv_desc.k_pos_bytes});
      spans.push_back({c.v, (size_t)rows * kv_desc.v_pos_bytes});
      spans.push_back({c.ik_raw, size_t(c.raw_slots ? c.raw_slots : rows) * 128 * sizeof(float)});
      spans.push_back({c.ik_pool, QsaPoolBytes(rows, c.pool_bf16)});
    }
    for (const auto& span : FixedSpans()) spans.push_back(span);
    return spans;
  }

  SequenceState(const Model& model, int ctx, bool compact = false, int mtp_rows = 0,
                const std::vector<std::pair<int, bool>>& extra_layers = {},
                bool pool_bf16 = kQsaPoolBf16, int kv_layout = kQsaKvLayoutFp16)
      : capacity(ctx), mtp_capacity(MtpCapacity(ctx, mtp_rows)), compact_state(compact),
        qsa_pool_bf16(pool_bf16), qsa_kv_layout(kv_layout) {
    const auto kv_desc = KvqLayoutDesc(kv_layout);
    for (int l = 0; l <= kLayers; ++l) {
      if (l == kLayers && compact) continue;
      if (l == kLayers || model.L[l].attn) {
        const int rows = l == kLayers ? mtp_capacity : ctx;
        QsaCache& c = qc[l];
        c.k = reinterpret_cast<__half*>(Zeros<uint8_t>((size_t)rows * kv_desc.k_pos_bytes));
        c.v = reinterpret_cast<__half*>(Zeros<uint8_t>((size_t)rows * kv_desc.v_pos_bytes));
        c.raw_slots = compact ? kQsaRawSlots : 0;
        c.ik_raw = Zeros<float>(size_t(c.raw_slots ? c.raw_slots : rows) * 128);
        c.ik_pool = reinterpret_cast<QsaPoolElem*>(Zeros<uint8_t>(QsaPoolBytes(rows, pool_bf16)));
        c.pool_bf16 = pool_bf16;
        c.kv_layout = kv_layout;
      } else {
        gstate[l] = Zeros<float>(kGdnStateBytes / sizeof(float));
        ghist[l] = Zeros<float>(kGdnHistBytes / sizeof(float));
        gpend[l] = Zeros<float>(PendBytes() / sizeof(float));
      }
    }
    int extra_gdn = 0;
    for (const auto& [state_id, is_qsa] : extra_layers) {
      if (is_qsa) {
        QsaCache& c = qc[state_id];
        c.k = reinterpret_cast<__half*>(Zeros<uint8_t>((size_t)ctx * kv_desc.k_pos_bytes));
        c.v = reinterpret_cast<__half*>(Zeros<uint8_t>((size_t)ctx * kv_desc.v_pos_bytes));
        c.raw_slots = compact ? kQsaRawSlots : 0;
        c.ik_raw = Zeros<float>(size_t(c.raw_slots ? c.raw_slots : ctx) * 128);
        c.ik_pool = reinterpret_cast<QsaPoolElem*>(Zeros<uint8_t>(QsaPoolBytes(ctx, pool_bf16)));
        c.pool_bf16 = pool_bf16;
        c.kv_layout = kv_layout;
      } else {
        gstate[state_id] = Zeros<float>(kGdnStateBytes / sizeof(float));
        ghist[state_id] = Zeros<float>(kGdnHistBytes / sizeof(float));
        gpend[state_id] = Zeros<float>(PendBytes() / sizeof(float));
        ++extra_gdn;
      }
    }
    ple_ring = Zeros<float>(kPleRingBytes / sizeof(float));
#if CRUCIBLE_DEBUG_NONFINITE & 16
    // a fresh sequence has no KV row, so every row is above its length. Reads above the length
    // must not reach an output. Not for gen --jobs: ResetForJob zeroes the KV again, so only the first job checks it.
    const auto spans = Spans();  // four KV spans per QSA cache first, then the fixed state
    for (size_t i = 0; i < 4 * qc.size(); ++i) HIP_OK(hipMemset(const_cast<void*>(spans[i].pointer), 0xFF, spans[i].bytes));
#endif
    // The admission formula and the copy list must name the same buffers.
    if (!FixedStateMatches(*this, PendBytes(), FixedBytesWithExtra(extra_gdn)))
      throw std::logic_error("sequence state buffers do not match SequenceState::FixedBytes");
  }
  void AllocateMtpCache() {
    if (qc.contains(kLayers)) return;
    const auto bytes = QsaCacheBytes(mtp_capacity, compact_state, qsa_pool_bf16, qsa_kv_layout);
    CacheBufferTransaction pending(bytes, [](size_t count) -> void* {
      void* pointer = nullptr;
      const hipError_t error = hipMalloc(&pointer, count);
      if (error != hipSuccess) throw std::runtime_error(std::string("MTP cache allocation failed: ") + hipGetErrorString(error));
      return pointer;
    }, [](void* pointer) { HIP_OK_CLEANUP(hipFree(pointer)); });  // runs in ~CacheBufferTransaction
    const auto& pointers = pending.Pointers();
    for (size_t i = 0; i < pointers.size(); ++i) {
#if CRUCIBLE_DEBUG_NONFINITE & 16
      const hipError_t error = hipMemset(pointers[i], 0xFF, bytes[i]);  // an earlier change, KV tail (see the constructor)
#else
      const hipError_t error = hipMemset(pointers[i], 0, bytes[i]);
#endif
      if (error != hipSuccess) throw std::runtime_error(std::string("MTP cache initialization failed: ") + hipGetErrorString(error));
    }
    qc.emplace(kLayers, QsaCache{static_cast<__half*>(pointers[0]), static_cast<__half*>(pointers[1]),
                               static_cast<float*>(pointers[2]), static_cast<QsaPoolElem*>(pointers[3]),
                               compact_state ? kQsaRawSlots : 0, qsa_pool_bf16, qsa_kv_layout});
    pending.Commit();
  }
  SequenceState(const SequenceState&) = delete;
  SequenceState& operator=(const SequenceState&) = delete;

  int EffectiveCapacity(int loop_passes) const noexcept {
    return (loop_passes >= 2 && borrowed_loop_ctx > 0) ? std::min(capacity, borrowed_loop_ctx) : capacity;
  }
  void AttachBorrowedQsa(int state_id, const QsaCache& cache, int bank_ctx = 0) {
    qc[state_id] = cache;
    borrowed_qsa_layers.push_back(state_id);
    if (bank_ctx > 0) borrowed_loop_ctx = bank_ctx;
  }
  void AttachBorrowedGdn(int state_id, float* gs, float* gh, float* gp) {
    gstate[state_id] = gs;
    ghist[state_id] = gh;
    gpend[state_id] = gp;
    borrowed_gdn_layers.push_back(state_id);
  }
  void DetachBorrowedLayers() {
    for (int id : borrowed_qsa_layers) qc.erase(id);
    for (int id : borrowed_gdn_layers) {
      gstate.erase(id);
      ghist.erase(id);
      gpend.erase(id);
    }
    borrowed_qsa_layers.clear();
    borrowed_gdn_layers.clear();
    borrowed_loop_ctx = 0;
  }
  ~SequenceState() {
    DetachBorrowedLayers();
    for (const auto& [l, c] : qc)
      for (void* p : {(void*)c.k, (void*)c.v, (void*)c.ik_raw, (void*)c.ik_pool}) HIP_OK_CLEANUP(hipFree(p));
    for (const auto* group : {&gstate, &ghist, &gpend})
      for (const auto& [l, p] : *group) HIP_OK_CLEANUP(hipFree(p));
    HIP_OK_CLEANUP(hipFree(ple_ring));
    if (mrope) HIP_OK_CLEANUP(hipFree(mrope));
    for (const auto& image : vision_images) if (image.embeds) HIP_OK_CLEANUP(hipFree(image.embeds));
    if (vision_x) HIP_OK_CLEANUP(hipFree(vision_x));
  }

  void Reset() {
    for (const auto& [l, s] : gstate) HIP_OK(hipMemset(s, 0, kGdnStateBytes));  // with the scale (0 means 1)
    gdn_lazy = false;
    gdn_bf16 = false;
    gdn_bf16_unknown = false;
    for (const auto& [l, h] : ghist) HIP_OK(hipMemset(h, 0, sizeof(float) * 16 * kGdnQkvWidth));
    HIP_OK(hipMemset(ple_ring, 0, sizeof(float) * 16 * kWide));
    hist.clear();
    retained.Reset();
  }
};
}  // namespace crucible
