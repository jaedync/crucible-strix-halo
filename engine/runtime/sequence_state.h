// Only mutable sequence state belongs here. Weights and projection scratch stay shared.
#pragma once

#include <algorithm>
#include <map>
#include <vector>

#include "../model/flashnext/model.h"
#include "../model/flashnext/vision_slices.h"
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
  // Single contiguous 256-byte-aligned device slab backing owned gstate, ghist, gpend, and ple_ring buffers.
  ScopedFixedSlab fixed_slab_;
  static void ReleaseFixedSlab(void* pointer) noexcept { HIP_OK_CLEANUP(hipFree(pointer)); }
  const uint8_t* FixedSlabBase() const noexcept { return fixed_slab_.ptr; }
  size_t FixedSlabBytes() const noexcept { return fixed_slab_.bytes; }
  // Image request context (engine/model/flashnext/multimodal.h). Reset() keeps it: the request owner binds it before
  // the prompt and clears it when the request ends, so text requests always see a null table.
  struct ImageSpan { int offset, count; const uint16_t* embeds; };
  int* mrope = nullptr;  // device [capacity][4], allocated by the first image request
  bool mrope_on = false;
  std::vector<ImageSpan> image_spans;
  // The images whose embeddings this request needs, in prompt order (image_spans[i] belongs to vision_images[i]).
  // An image's embeddings exist from its first encoder slice until the prompt cursor passes its end, so a batch
  // slot holds only the images that overlap one prompt chunk (train13-audit L1).
  struct BoundImage { BoundVisionImage image; uint16_t* embeds = nullptr; };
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
      if (c.k) spans.push_back({c.k, (size_t)rows * kv_desc.k_pos_bytes});
      if (c.v) spans.push_back({c.v, (size_t)rows * kv_desc.v_pos_bytes});
      if (c.ik_raw) spans.push_back({c.ik_raw, size_t(c.raw_slots ? c.raw_slots : rows) * 128 * sizeof(float)});
      if (c.ik_pool) spans.push_back({c.ik_pool, QsaPoolBytes(rows, c.pool_bf16)});
    }
    for (const auto& span : FixedSpans()) spans.push_back(span);
    return spans;
  }

  SequenceState(const Model& model, int ctx, bool compact = false, int mtp_rows = 0,
                const std::vector<std::pair<int, bool>>& extra_layers = {},
                bool pool_bf16 = kQsaPoolBf16, int kv_layout = kQsaKvLayoutFp16, bool paged_qsa = false)
      : capacity(ctx), mtp_capacity(MtpCapacity(ctx, mtp_rows)), compact_state(compact),
        qsa_pool_bf16(pool_bf16), qsa_kv_layout(kv_layout) {
    try {
      const auto kv_desc = KvqLayoutDesc(kv_layout);
      std::vector<std::pair<int, int>> qsa_layers;
      std::vector<int> gdn_layers;
      qsa_layers.reserve(size_t(kLayers / kQsaPeriod) + 1 + extra_layers.size());
      gdn_layers.reserve(size_t(kLayers) + extra_layers.size());
      for (int l = 0; l <= kLayers; ++l) {
        if (l == kLayers && compact) continue;
        if (l == kLayers || model.L[l].attn) {
          qsa_layers.emplace_back(l, l == kLayers ? mtp_capacity : ctx);
        } else {
          gdn_layers.push_back(l);
        }
      }
      int extra_gdn = 0;
      for (const auto& [state_id, is_qsa] : extra_layers) {
        if (is_qsa) {
          qsa_layers.emplace_back(state_id, ctx);
        } else {
          gdn_layers.push_back(state_id);
          ++extra_gdn;
        }
      }
      // Coalesce fixed per-slot GDN and PLE buffers into one 256-byte-aligned slab to avoid ROCr 2 MiB granule waste.
      const size_t pend_bytes = PendBytes();
      const FixedStateSlabPlan slab_plan = PlanFixedStateSlab(std::move(gdn_layers), pend_bytes);
      if (slab_plan.total_bytes > 0) {
        fixed_slab_ = ScopedFixedSlab(Zeros<uint8_t>(slab_plan.total_bytes), slab_plan.total_bytes, &ReleaseFixedSlab);
      }
      BindFixedStateSlab(*this, fixed_slab_.ptr, slab_plan);
      for (const auto& [layer_id, rows] : qsa_layers) {
        if (qc.contains(layer_id)) throw std::invalid_argument("sequence state received duplicate QSA layer ID");
        QsaCache& c = qc[layer_id];
        c = QsaCache{};
        if (paged_qsa && layer_id < kLayers) {
          // Unified dynamic paged KV pool owns K, V, and ik_pool in chunked GPU segments.
          // Each active slot only keeps its O(1) 8 KiB raw indexer ring.
          c.raw_slots = kQsaRawSlots;
          c.ik_raw = Zeros<float>(size_t(kQsaRawSlots) * 128);
        } else {
          c.k = reinterpret_cast<__half*>(Zeros<uint8_t>((size_t)rows * kv_desc.k_pos_bytes));
          c.v = reinterpret_cast<__half*>(Zeros<uint8_t>((size_t)rows * kv_desc.v_pos_bytes));
          c.raw_slots = compact ? kQsaRawSlots : 0;
          c.ik_raw = Zeros<float>(size_t(c.raw_slots ? c.raw_slots : rows) * 128);
          c.ik_pool = reinterpret_cast<QsaPoolElem*>(Zeros<uint8_t>(QsaPoolBytes(rows, pool_bf16)));
        }
        c.pool_bf16 = pool_bf16;
        c.kv_layout = kv_layout;
      }
#if CRUCIBLE_DEBUG_NONFINITE & 16
      // a fresh sequence has no KV row, so every row is above its length. Reads above the length
      // must not reach an output. Not for gen --jobs: ResetForJob zeroes the KV again, so only the first job checks it.
      const auto spans = Spans();  // four KV spans per QSA cache first, then the fixed state
      for (size_t i = 0; i < 4 * qc.size(); ++i) HIP_OK(hipMemset(const_cast<void*>(spans[i].pointer), 0xFF, spans[i].bytes));
#endif
      // The admission formula and the copy list must name the same buffers.
      if (!FixedStateMatches(*this, pend_bytes, FixedBytesWithExtra(extra_gdn)))
        throw std::logic_error("sequence state buffers do not match SequenceState::FixedBytes");
    } catch (...) {
      ReleaseOwned();
      throw;
    }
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

  void BindPagedQsa(int layer_id, const QsaPagedLayerSegs* segs, const int32_t* page_ids) {
    QsaCache& c = qc.at(layer_id);
    c.paged_segs = segs;
    c.page_ids = page_ids;
  }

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
  void DetachBorrowedLayers() noexcept {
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
  void ReleaseOwned() noexcept {
    DetachBorrowedLayers();
    for (const auto& [l, c] : qc)
      for (void* p : {(void*)c.k, (void*)c.v, (void*)c.ik_raw, (void*)c.ik_pool})
        if (p) HIP_OK_CLEANUP(hipFree(p));
    qc.clear();
    gstate.clear();
    ghist.clear();
    gpend.clear();
    ple_ring = nullptr;
    fixed_slab_.Release();
    if (mrope) {
      HIP_OK_CLEANUP(hipFree(mrope));
      mrope = nullptr;
    }
    for (auto& image : vision_images) {
      if (image.embeds) {
        HIP_OK_CLEANUP(hipFree(image.embeds));
        image.embeds = nullptr;
      }
    }
    vision_images.clear();
    if (vision_x) {
      HIP_OK_CLEANUP(hipFree(vision_x));
      vision_x = nullptr;
    }
  }
  ~SequenceState() { ReleaseOwned(); }

  void Reset() {
    if (fixed_slab_.ptr && fixed_slab_.bytes) HIP_OK(hipMemset(fixed_slab_.ptr, 0, fixed_slab_.bytes));
    for (int id : borrowed_gdn_layers) {
      HIP_OK(hipMemset(gstate.at(id), 0, kGdnStateBytes));  // with the scale (0 means 1)
      HIP_OK(hipMemset(ghist.at(id), 0, kGdnHistBytes));
    }
    gdn_lazy = false;
    gdn_bf16 = false;
    gdn_bf16_unknown = false;
    hist.clear();
    retained.Reset();
  }
};
}  // namespace crucible
