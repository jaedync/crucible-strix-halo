// HIP device per-slot KV/KDA state (BF16 KDA state + FP8 E4M3FN latent MLA KV + BF16 kpool=4 DSA indexer
// with rolling kpool tail, staying <= 1.7625 GiB/slot at 256K matching PlanGlm5NextSlotBytes) and shared
// activation/EXL3 scratch workspace for GLM-5.3-Flash (glm5_next).
#pragma once

#include "../../exl3/exl3.h"
#include "../../gfx1151/common.h"
#include "../../layers/numerics.h"
#include "arena_plan.h"
#include "config.h"
#include "kv_pool_layout.h"
#include "prefix_snapshot.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace crucible::glm5next {

// Unified linear weight reference (POD, no __global__ kernels so FFI and kernel TUs share it cleanly):
//   k == 0         => dense FP32 (dense_w) or lossless FP16 (dense_w_f16) [out_dim, in_dim] (+ optional bias [out_dim])
//   k in 2..8      => EXL3 mul1 integer width (8*k dwords/tile)
//   k in {25, 35}  => EXL3 mul1 half-integer width (K2.5 = 20 dwords/tile, K3.5 = 28 dwords/tile)
struct Glm5NextLinearRef {
  int in_dim = 0;
  int out_dim = 0;
  int k = 0;
  const uint32_t* tiles = nullptr;
  const __half* suh = nullptr;
  const __half* svh = nullptr;
  const float* dense_w = nullptr;
  const float* bias = nullptr;
  const __half* dense_w_f16 = nullptr;

  bool IsExl3() const noexcept { return k > 0 && tiles != nullptr; }
  bool IsDenseF16() const noexcept { return !IsExl3() && dense_w_f16 != nullptr; }
  bool IsValid() const noexcept { return in_dim > 0 && out_dim > 0 && (IsExl3() || dense_w != nullptr || dense_w_f16 != nullptr); }
};

struct Glm5NextExl3Scratch {
  size_t max_io = 0;
  size_t max_in_io = 0;
  size_t partial_elems = 0;
  size_t xh_packed_elems = 0;
  size_t half_copy_elems = 0;
  int exl3_r = 0;
  int half_desc_max_items = 0;
  __half* xh = nullptr;
  __half* xh_packed = nullptr;
  __half* half_copy = nullptr;
  void* half_desc = nullptr;
  float* partial = nullptr;
  unsigned* done = nullptr;
};

struct Glm5NextDsaRadixScratch;

struct Glm5NextDeviceExpert {
  Glm5NextLinearRef gate;
  Glm5NextLinearRef up;
  Glm5NextLinearRef down;
};

struct Glm5NextPinnedBuffer {
  uint8_t* data = nullptr;
  Glm5NextPinnedBuffer() = default;
  Glm5NextPinnedBuffer(const Glm5NextPinnedBuffer&) = delete;
  Glm5NextPinnedBuffer& operator=(const Glm5NextPinnedBuffer&) = delete;
  ~Glm5NextPinnedBuffer() {
    if (data) HIP_OK_CLEANUP(hipHostFree(data));
  }
  uint8_t* Allocate(size_t bytes) {
    if (hipHostMalloc(&data, bytes) != hipSuccess) {
      (void)hipGetLastError();
      data = nullptr;
    }
    return data;
  }
};

// Dynamic chunked paged GPU KV slab shared by all concurrent GLM-5.3-Flash slots.
// Owns:
//  - Fixed-address device segment pointer table (`dev_tables`) so captured hipGraphs stay valid across expand/shrink.
//  - Dynamically allocated segments `0..max_segments-1` (allocated non-fatally on demand, freed only after device sync).
//  - Dedicated overflow segment at slot `kGlm5NextKvOverflowSeg` (`256`) with `max_slots` pages for speculative rollback.
//  - One-page GPU staging buffer (`geom.page_payload_bytes`) for async SSD spill/reload serialization.
struct Glm5NextUnifiedKvSlab {
  Glm5NextConfig cfg;
  Glm5NextPagedKvGeometry geom;
  int pages_per_segment = kGlm5NextKvDefaultPagesPerSegment;
  int max_segments = 0;
  int max_slots = 1;
  int num_mla = 0;
  int num_mtp = 0;
  bool has_mtp_kpool = false;
  int kpool_blocks_per_page = 0;
  std::vector<int> mla_layers;
  std::vector<int> layer_to_mla_idx;

  Glm5NextKvSegTables host_tables{};
  Glm5NextKvSegTables* dev_tables = nullptr;
  std::vector<uint8_t*> segment_bases;
  uint8_t* overflow_base = nullptr;
  size_t overflow_bytes = 0;
  uint8_t* stage_page_dev = nullptr;
  size_t segment_alloc_bytes = 0;

  struct SegmentOffsets {
    std::vector<size_t> mla_fp8;
    std::vector<size_t> mla_scale;
    std::vector<size_t> mla_kpool;
    std::vector<size_t> mtp_fp8;
    std::vector<size_t> mtp_scale;
    std::vector<size_t> mtp_kpool;
    size_t total_bytes = 0;
  };

  SegmentOffsets ComputeSegmentOffsets(int npages) const {
    SegmentOffsets o;
    o.mla_fp8.assign(static_cast<size_t>(num_mla), 0);
    o.mla_scale.assign(static_cast<size_t>(num_mla), 0);
    o.mla_kpool.assign(static_cast<size_t>(num_mla), 0);
    o.mtp_fp8.assign(static_cast<size_t>(num_mtp), 0);
    o.mtp_scale.assign(static_cast<size_t>(num_mtp), 0);
    o.mtp_kpool.assign(static_cast<size_t>(num_mtp), 0);

    const auto& g = cfg.geom;
    const size_t toks = CheckedMulBytes(static_cast<size_t>(npages), static_cast<size_t>(kGlm5NextKvPageTokens));
    const size_t fp8_b = CheckedMulBytes(toks, static_cast<size_t>(g.kv_lora_rank));
    const size_t sc_b = CheckedMulBytes(toks, sizeof(float));
    const size_t kp_blks = CheckedMulBytes(static_cast<size_t>(npages), static_cast<size_t>(kpool_blocks_per_page));
    const size_t kp_b = CheckedMul3(kp_blks, static_cast<size_t>(g.index_head_dim), sizeof(uint16_t));

    size_t off = 0;
    auto bump = [&](size_t bytes) -> size_t {
      const size_t cur = off;
      off = CheckedAddBytes(off, Align256(bytes));
      return cur;
    };
    for (int l = 0; l < num_mla; ++l) {
      o.mla_fp8[static_cast<size_t>(l)] = bump(fp8_b);
      o.mla_scale[static_cast<size_t>(l)] = bump(sc_b);
      if (kp_b > 0) o.mla_kpool[static_cast<size_t>(l)] = bump(kp_b);
    }
    for (int m = 0; m < num_mtp; ++m) {
      o.mtp_fp8[static_cast<size_t>(m)] = bump(fp8_b);
      o.mtp_scale[static_cast<size_t>(m)] = bump(sc_b);
      if (has_mtp_kpool && kp_b > 0) o.mtp_kpool[static_cast<size_t>(m)] = bump(kp_b);
    }
    o.total_bytes = off;
    return o;
  }

  Glm5NextUnifiedKvSlab() = default;
  Glm5NextUnifiedKvSlab(const Glm5NextConfig& c, int pps, int max_segs, int slots)
      : cfg(c),
        geom(ComputeGlm5NextPagedKvGeometry(c)),
        pages_per_segment(pps),
        max_segments(max_segs),
        max_slots(std::max(1, slots)) {
    if (pages_per_segment <= 0 || static_cast<uint32_t>(pages_per_segment) > kGlm5NextKvMaxPagesPerSeg) {
      throw std::invalid_argument("glm5_next kv slab: pages_per_segment out of range");
    }
    if (max_segments <= 0 || static_cast<uint32_t>(max_segments) > kGlm5NextKvMaxSegments) {
      throw std::invalid_argument("glm5_next kv slab: max_segments out of range");
    }
    if (slots <= 0 || static_cast<uint32_t>(slots) > kGlm5NextKvMaxPagesPerSeg) {
      throw std::invalid_argument("glm5_next kv slab: max_slots out of range");
    }
    const auto& g = cfg.geom;
    layer_to_mla_idx.assign(static_cast<size_t>(g.num_hidden_layers), -1);
    for (int l = 0; l < g.num_hidden_layers; ++l) {
      if (cfg.layer_types[static_cast<size_t>(l)] == LayerKind::kMlaDsa) {
        layer_to_mla_idx[static_cast<size_t>(l)] = static_cast<int>(mla_layers.size());
        mla_layers.push_back(l);
      }
    }
    num_mla = static_cast<int>(mla_layers.size());
    num_mtp = g.num_nextn_predict_layers;
    if (num_mla > kGlm5NextKvMaxMlaLayers || num_mtp > kGlm5NextKvMaxMtpLayers) {
      throw std::invalid_argument("glm5_next kv slab: layer count exceeds fixed segment table capacity");
    }
    has_mtp_kpool = !g.index_share_for_mtp_iteration && num_mtp > 0;
    kpool_blocks_per_page = geom.blocks_per_page;
    host_tables.num_mla = num_mla;
    host_tables.num_mtp = num_mtp;
    host_tables.kv_lora_rank = g.kv_lora_rank;
    host_tables.index_head_dim = g.index_head_dim;
    host_tables.index_kpool = g.index_kpool;
    host_tables.blocks_per_page = kpool_blocks_per_page;
    host_tables.share_mtp_idx = has_mtp_kpool ? 0 : 1;
    segment_bases.assign(static_cast<size_t>(max_segments), nullptr);

    const SegmentOffsets seg_off = ComputeSegmentOffsets(pages_per_segment);
    segment_alloc_bytes = seg_off.total_bytes;

    const SegmentOffsets ovf_off = ComputeSegmentOffsets(max_slots);
    overflow_bytes = ovf_off.total_bytes;

    try {
      HIP_OK(hipMalloc(&dev_tables, sizeof(Glm5NextKvSegTables)));
      HIP_OK(hipMemset(dev_tables, 0, sizeof(Glm5NextKvSegTables)));

      HIP_OK(hipMalloc(&overflow_base, overflow_bytes));
      HIP_OK(hipMemset(overflow_base, 0, overflow_bytes));

      HIP_OK(hipMalloc(&stage_page_dev, geom.page_payload_bytes));
      HIP_OK(hipMemset(stage_page_dev, 0, geom.page_payload_bytes));

      BindSlotPointers(kGlm5NextKvOverflowSeg, overflow_base, ovf_off);
      HIP_OK(hipMemcpy(dev_tables, &host_tables, sizeof(Glm5NextKvSegTables), hipMemcpyHostToDevice));
    } catch (...) {
      Release();
      throw;
    }
  }

  ~Glm5NextUnifiedKvSlab() { Release(); }
  Glm5NextUnifiedKvSlab(const Glm5NextUnifiedKvSlab&) = delete;
  Glm5NextUnifiedKvSlab& operator=(const Glm5NextUnifiedKvSlab&) = delete;

  void BindSlotPointers(int slot, uint8_t* ptr, const SegmentOffsets& o) noexcept {
    for (int l = 0; l < num_mla; ++l) {
      host_tables.mla_fp8[l][slot] = ptr ? (ptr + o.mla_fp8[static_cast<size_t>(l)]) : nullptr;
      host_tables.mla_scale[l][slot] =
          ptr ? reinterpret_cast<float*>(ptr + o.mla_scale[static_cast<size_t>(l)]) : nullptr;
      host_tables.mla_kpool[l][slot] =
          (ptr && kpool_blocks_per_page > 0)
              ? reinterpret_cast<uint16_t*>(ptr + o.mla_kpool[static_cast<size_t>(l)])
              : nullptr;
    }
    for (int m = 0; m < num_mtp; ++m) {
      host_tables.mtp_fp8[m][slot] = ptr ? (ptr + o.mtp_fp8[static_cast<size_t>(m)]) : nullptr;
      host_tables.mtp_scale[m][slot] =
          ptr ? reinterpret_cast<float*>(ptr + o.mtp_scale[static_cast<size_t>(m)]) : nullptr;
      host_tables.mtp_kpool[m][slot] =
          (ptr && has_mtp_kpool && kpool_blocks_per_page > 0)
              ? reinterpret_cast<uint16_t*>(ptr + o.mtp_kpool[static_cast<size_t>(m)])
              : nullptr;
    }
  }

  // Non-fatal segment allocation: leaves host_tables and dev_tables untouched on hipMalloc failure.
  bool TryAllocateSegment(int seg_id) noexcept {
    if (seg_id < 0 || seg_id >= max_segments) return false;
    if (segment_bases[static_cast<size_t>(seg_id)] != nullptr) return true;
    uint8_t* ptr = nullptr;
    if (hipMalloc(&ptr, segment_alloc_bytes) != hipSuccess || !ptr) {
      (void)hipGetLastError();
      return false;
    }
    if (hipMemset(ptr, 0, segment_alloc_bytes) != hipSuccess) {
      (void)hipGetLastError();
      (void)hipFree(ptr);
      return false;
    }
    const SegmentOffsets o = ComputeSegmentOffsets(pages_per_segment);
    BindSlotPointers(seg_id, ptr, o);
    if (hipMemcpy(dev_tables, &host_tables, sizeof(Glm5NextKvSegTables), hipMemcpyHostToDevice) != hipSuccess) {
      (void)hipGetLastError();
      BindSlotPointers(seg_id, nullptr, o);
      (void)hipFree(ptr);
      return false;
    }
    segment_bases[static_cast<size_t>(seg_id)] = ptr;
    return true;
  }

  // Synchronizes all device work before clearing segment slot pointers and calling hipFree.
  void FreeSegment(int seg_id) {
    if (seg_id < 0 || seg_id >= max_segments) return;
    uint8_t* ptr = segment_bases[static_cast<size_t>(seg_id)];
    if (!ptr) return;
    HIP_OK(hipDeviceSynchronize());
    const SegmentOffsets o = ComputeSegmentOffsets(pages_per_segment);
    BindSlotPointers(seg_id, nullptr, o);
    HIP_OK(hipMemcpy(dev_tables, &host_tables, sizeof(Glm5NextKvSegTables), hipMemcpyHostToDevice));
    HIP_OK(hipFree(ptr));
    segment_bases[static_cast<size_t>(seg_id)] = nullptr;
  }

  uint16_t* HostResolveMlaKpoolBlockPtr(int mla_idx, int32_t gpu_pid, int blk_in_page) const noexcept {
    if (mla_idx < 0 || mla_idx >= num_mla || kpool_blocks_per_page <= 0) return nullptr;
    const uint32_t pid = static_cast<uint32_t>(gpu_pid);
    const uint32_t seg = pid >> kGlm5NextKvSegShift;
    const uint32_t loc = pid & kGlm5NextKvSegMask;
    if (seg >= kGlm5NextKvTableSlots) return nullptr;
    uint16_t* base = host_tables.mla_kpool[mla_idx][seg];
    if (!base) return nullptr;
    const size_t seg_blk =
        static_cast<size_t>(loc) * static_cast<size_t>(kpool_blocks_per_page) + static_cast<size_t>(blk_in_page);
    return base + seg_blk * static_cast<size_t>(cfg.geom.index_head_dim);
  }

  uint16_t* HostResolveMtpKpoolBlockPtr(int mtp_idx, int32_t gpu_pid, int blk_in_page) const noexcept {
    if (!has_mtp_kpool || mtp_idx < 0 || mtp_idx >= num_mtp || kpool_blocks_per_page <= 0) return nullptr;
    const uint32_t pid = static_cast<uint32_t>(gpu_pid);
    const uint32_t seg = pid >> kGlm5NextKvSegShift;
    const uint32_t loc = pid & kGlm5NextKvSegMask;
    if (seg >= kGlm5NextKvTableSlots) return nullptr;
    uint16_t* base = host_tables.mtp_kpool[mtp_idx][seg];
    if (!base) return nullptr;
    const size_t seg_blk =
        static_cast<size_t>(loc) * static_cast<size_t>(kpool_blocks_per_page) + static_cast<size_t>(blk_in_page);
    return base + seg_blk * static_cast<size_t>(cfg.geom.index_head_dim);
  }

  void Release() noexcept {
    for (uint8_t*& p : segment_bases) {
      if (p) {
        (void)hipFree(p);
        p = nullptr;
      }
    }
    if (stage_page_dev) {
      (void)hipFree(stage_page_dev);
      stage_page_dev = nullptr;
    }
    if (overflow_base) {
      (void)hipFree(overflow_base);
      overflow_base = nullptr;
    }
    if (dev_tables) {
      (void)hipFree(dev_tables);
      dev_tables = nullptr;
    }
  }
};

// One contiguous GPU allocation holding all recurrent KDA + FP8 MLA/DSA states for one serving slot.
// Contiguous mode allocates the full per-slot KV slab; paged mode allocates only O(1) KDA + DSA tail +
// last_hidden + fixed d_page_ids and binds MLA/MTP KV/index storage to a shared Glm5NextUnifiedKvSlab.
struct Glm5NextDeviceState {
  Glm5NextConfig cfg;
  int max_ctx = 0;
  int pos = 0;
  int mtp_warmed_pos = 0;
  int last_mla_layer = -1;
  uint8_t* base = nullptr;
  size_t total_bytes = 0;
  size_t fixed_checkpoint_bytes = 0;
  uint64_t state_uid = 0;

  const Glm5NextUnifiedKvSlab* kv_slab = nullptr;
  int kv_slot_index = -1;
  int32_t* d_page_ids = nullptr;
  int page_ids_cap = 0;
  std::vector<int32_t> host_page_ids;

  std::vector<Glm5NextKdaSlotState> kda;
  std::vector<Glm5NextMlaSlotState> mla;
  std::vector<Glm5NextMlaSlotState> mtp_mla;
  float* last_hidden = nullptr;

  static uint64_t NextStateUid() noexcept {
    static std::atomic<uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
  }

  Glm5NextDeviceState() = default;
  Glm5NextDeviceState(const Glm5NextConfig& c, int max_context)
      : cfg(c), max_ctx(max_context), pos(0), state_uid(NextStateUid()) {
    const auto& g = cfg.geom;
    if (!g.IsValid() || max_ctx <= 0) {
      throw std::invalid_argument("glm5_next state: invalid config or max_context");
    }
    if (cfg.layer_types.size() != static_cast<size_t>(g.num_hidden_layers)) {
      throw std::invalid_argument("glm5_next state: layer_types mismatch");
    }
    const size_t conv_bytes = CheckedMul3(static_cast<size_t>(std::max(0, g.kda_short_conv_kernel - 1)),
                                          CheckedMulBytes(3u, static_cast<size_t>(g.KdaProjWidth())), sizeof(float));
    const size_t kda_s_bytes = CheckedMul4(static_cast<size_t>(g.kda_num_heads), static_cast<size_t>(g.kda_head_dim),
                                           static_cast<size_t>(g.kda_head_dim), sizeof(uint16_t));
    const size_t kv_fp8_bytes = CheckedMulBytes(static_cast<size_t>(max_ctx), static_cast<size_t>(g.kv_lora_rank));
    const size_t kv_sc_bytes = CheckedMulBytes(static_cast<size_t>(max_ctx), sizeof(float));
    const size_t n_blocks = CeilDiv(static_cast<size_t>(max_ctx), static_cast<size_t>(g.index_kpool));
    const size_t pool_bf16_bytes = CheckedMul3(n_blocks, static_cast<size_t>(g.index_head_dim), sizeof(uint16_t));
    const size_t tail_f32_bytes =
        CheckedMul3(static_cast<size_t>(g.index_kpool), static_cast<size_t>(g.index_head_dim), sizeof(float));

    size_t off = 0;
    auto bump = [&](size_t b) -> size_t {
      const size_t cur = off;
      off = CheckedAddBytes(off, Align256(b));
      return cur;
    };

    const size_t num_layers = static_cast<size_t>(g.num_hidden_layers);
    const size_t num_mtp = static_cast<size_t>(g.num_nextn_predict_layers);
    std::vector<size_t> kda_conv_off(num_layers, 0), kda_s_off(num_layers, 0);
    std::vector<size_t> mla_fp8_off(num_layers, 0), mla_sc_off(num_layers, 0), mla_ip_off(num_layers, 0),
        mla_tk_off(num_layers, 0), mla_tg_off(num_layers, 0);
    std::vector<size_t> mtp_fp8_off(num_mtp, 0), mtp_sc_off(num_mtp, 0), mtp_ip_off(num_mtp, 0),
        mtp_tk_off(num_mtp, 0), mtp_tg_off(num_mtp, 0);

    for (size_t l = 0; l < num_layers; ++l) {
      if (cfg.layer_types[l] == LayerKind::kLinearKda) {
        kda_conv_off[l] = bump(conv_bytes);
        kda_s_off[l] = bump(kda_s_bytes);
      } else {
        last_mla_layer = static_cast<int>(l);
        mla_fp8_off[l] = bump(kv_fp8_bytes);
        mla_sc_off[l] = bump(kv_sc_bytes);
        mla_ip_off[l] = bump(pool_bf16_bytes);
        mla_tk_off[l] = bump(tail_f32_bytes);
        mla_tg_off[l] = bump(tail_f32_bytes);
      }
    }
    const bool share_mtp_idx = g.index_share_for_mtp_iteration && (last_mla_layer >= 0);
    for (size_t m = 0; m < num_mtp; ++m) {
      mtp_fp8_off[m] = bump(kv_fp8_bytes);
      mtp_sc_off[m] = bump(kv_sc_bytes);
      if (!share_mtp_idx) {
        mtp_ip_off[m] = bump(pool_bf16_bytes);
        mtp_tk_off[m] = bump(tail_f32_bytes);
        mtp_tg_off[m] = bump(tail_f32_bytes);
      }
    }
    const size_t last_h_off = bump(CheckedMulBytes(static_cast<size_t>(g.hidden_size), sizeof(float)));
    total_bytes = off;

    try {
      HIP_OK(hipMalloc(&base, total_bytes));
      HIP_OK(hipMemset(base, 0, total_bytes));
    } catch (...) {
      Release();
      throw;
    }

    kda.resize(num_layers);
    mla.resize(num_layers);
    for (size_t l = 0; l < num_layers; ++l) {
      if (cfg.layer_types[l] == LayerKind::kLinearKda) {
        kda[l].conv_state = reinterpret_cast<float*>(base + kda_conv_off[l]);
        kda[l].recurrent_state_bf16 = reinterpret_cast<uint16_t*>(base + kda_s_off[l]);
      } else {
        mla[l].latent_kv_fp8 = base + mla_fp8_off[l];
        mla[l].latent_kv_scale = reinterpret_cast<float*>(base + mla_sc_off[l]);
        mla[l].idx_kpool_bf16 = reinterpret_cast<uint16_t*>(base + mla_ip_off[l]);
        mla[l].idx_tail_k = reinterpret_cast<float*>(base + mla_tk_off[l]);
        mla[l].idx_tail_gate = reinterpret_cast<float*>(base + mla_tg_off[l]);
      }
    }
    mtp_mla.resize(num_mtp);
    for (size_t m = 0; m < num_mtp; ++m) {
      mtp_mla[m].latent_kv_fp8 = base + mtp_fp8_off[m];
      mtp_mla[m].latent_kv_scale = reinterpret_cast<float*>(base + mtp_sc_off[m]);
      if (!share_mtp_idx) {
        mtp_mla[m].idx_kpool_bf16 = reinterpret_cast<uint16_t*>(base + mtp_ip_off[m]);
        mtp_mla[m].idx_tail_k = reinterpret_cast<float*>(base + mtp_tk_off[m]);
        mtp_mla[m].idx_tail_gate = reinterpret_cast<float*>(base + mtp_tg_off[m]);
      }
    }
    last_hidden = reinterpret_cast<float*>(base + last_h_off);
  }

  // Paged constructor: allocates ONLY O(1) KDA recurrent/conv state + rolling DSA tails + last_hidden +
  // fixed-address d_page_ids, binding MLA and MTP KV/index storage to the shared Glm5NextUnifiedKvSlab.
  Glm5NextDeviceState(const Glm5NextConfig& c, int max_context, const Glm5NextUnifiedKvSlab* slab, int slot_index)
      : cfg(c),
        max_ctx(max_context),
        pos(0),
        state_uid(NextStateUid()),
        kv_slab(slab),
        kv_slot_index(slot_index) {
    const auto& g = cfg.geom;
    if (!g.IsValid() || max_ctx <= 0 || !kv_slab || slot_index < 0 || slot_index >= kv_slab->max_slots) {
      throw std::invalid_argument("glm5_next paged state: invalid config, max_context, slab, or slot_index");
    }
    if (cfg.layer_types.size() != static_cast<size_t>(g.num_hidden_layers)) {
      throw std::invalid_argument("glm5_next paged state: layer_types mismatch");
    }
    const size_t conv_bytes = CheckedMul3(static_cast<size_t>(std::max(0, g.kda_short_conv_kernel - 1)),
                                          CheckedMulBytes(3u, static_cast<size_t>(g.KdaProjWidth())), sizeof(float));
    const size_t kda_s_bytes = CheckedMul4(static_cast<size_t>(g.kda_num_heads), static_cast<size_t>(g.kda_head_dim),
                                           static_cast<size_t>(g.kda_head_dim), sizeof(uint16_t));
    const size_t tail_f32_bytes =
        CheckedMul3(static_cast<size_t>(g.index_kpool), static_cast<size_t>(g.index_head_dim), sizeof(float));

    size_t off = 0;
    auto bump = [&](size_t b) -> size_t {
      const size_t cur = off;
      off = CheckedAddBytes(off, Align256(b));
      return cur;
    };

    const size_t num_layers = static_cast<size_t>(g.num_hidden_layers);
    const size_t num_mtp = static_cast<size_t>(g.num_nextn_predict_layers);
    std::vector<size_t> kda_conv_off(num_layers, 0), kda_s_off(num_layers, 0);
    std::vector<size_t> mla_tk_off(num_layers, 0), mla_tg_off(num_layers, 0);
    std::vector<size_t> mtp_tk_off(num_mtp, 0), mtp_tg_off(num_mtp, 0);

    for (size_t l = 0; l < num_layers; ++l) {
      if (cfg.layer_types[l] == LayerKind::kLinearKda) {
        kda_conv_off[l] = bump(conv_bytes);
        kda_s_off[l] = bump(kda_s_bytes);
      } else {
        last_mla_layer = static_cast<int>(l);
        mla_tk_off[l] = bump(tail_f32_bytes);
        mla_tg_off[l] = bump(tail_f32_bytes);
      }
    }
    const bool share_mtp_idx = g.index_share_for_mtp_iteration && (last_mla_layer >= 0);
    for (size_t m = 0; m < num_mtp; ++m) {
      if (!share_mtp_idx) {
        mtp_tk_off[m] = bump(tail_f32_bytes);
        mtp_tg_off[m] = bump(tail_f32_bytes);
      }
    }
    const size_t last_h_off = bump(CheckedMulBytes(static_cast<size_t>(g.hidden_size), sizeof(float)));
    fixed_checkpoint_bytes = off;

    page_ids_cap = (max_ctx + kGlm5NextKvPageTokens - 1) / kGlm5NextKvPageTokens + 2;
    const size_t page_ids_off = bump(static_cast<size_t>(page_ids_cap) * sizeof(int32_t));
    total_bytes = off;

    try {
      HIP_OK(hipMalloc(&base, total_bytes));
      HIP_OK(hipMemset(base, 0, total_bytes));
    } catch (...) {
      Release();
      throw;
    }

    d_page_ids = reinterpret_cast<int32_t*>(base + page_ids_off);
    const int32_t ovf_pid = Glm5NextOverflowGpuPageId(kv_slot_index);
    host_page_ids.assign(static_cast<size_t>(page_ids_cap), ovf_pid);
    HIP_OK(hipMemcpy(d_page_ids, host_page_ids.data(), host_page_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    kda.resize(num_layers);
    mla.resize(num_layers);
    for (size_t l = 0; l < num_layers; ++l) {
      if (cfg.layer_types[l] == LayerKind::kLinearKda) {
        kda[l].conv_state = reinterpret_cast<float*>(base + kda_conv_off[l]);
        kda[l].recurrent_state_bf16 = reinterpret_cast<uint16_t*>(base + kda_s_off[l]);
      } else {
        const int mla_idx = kv_slab->layer_to_mla_idx[l];
        mla[l].idx_tail_k = reinterpret_cast<float*>(base + mla_tk_off[l]);
        mla[l].idx_tail_gate = reinterpret_cast<float*>(base + mla_tg_off[l]);
        mla[l].latent_kv_fp8_segs = kv_slab->dev_tables->mla_fp8[mla_idx];
        mla[l].latent_kv_scale_segs = kv_slab->dev_tables->mla_scale[mla_idx];
        mla[l].idx_kpool_bf16_segs = kv_slab->dev_tables->mla_kpool[mla_idx];
        mla[l].page_ids = d_page_ids;
        mla[l].pos_shift = 0;
      }
    }
    mtp_mla.resize(num_mtp);
    for (size_t m = 0; m < num_mtp; ++m) {
      mtp_mla[m].latent_kv_fp8_segs = kv_slab->dev_tables->mtp_fp8[m];
      mtp_mla[m].latent_kv_scale_segs = kv_slab->dev_tables->mtp_scale[m];
      mtp_mla[m].page_ids = d_page_ids;
      mtp_mla[m].pos_shift = 1;  // Shifted draft page alignment: row mpos lives at slot mpos + 1!
      if (!share_mtp_idx) {
        mtp_mla[m].idx_tail_k = reinterpret_cast<float*>(base + mtp_tk_off[m]);
        mtp_mla[m].idx_tail_gate = reinterpret_cast<float*>(base + mtp_tg_off[m]);
        mtp_mla[m].idx_kpool_bf16_segs = kv_slab->dev_tables->mtp_kpool[m];
      }
    }
    last_hidden = reinterpret_cast<float*>(base + last_h_off);
  }

  ~Glm5NextDeviceState() { Release(); }
  Glm5NextDeviceState(const Glm5NextDeviceState&) = delete;
  Glm5NextDeviceState& operator=(const Glm5NextDeviceState&) = delete;
  Glm5NextDeviceState(Glm5NextDeviceState&& o) noexcept
      : cfg(std::move(o.cfg)),
        max_ctx(o.max_ctx),
        pos(o.pos),
        mtp_warmed_pos(o.mtp_warmed_pos),
        last_mla_layer(o.last_mla_layer),
        base(o.base),
        total_bytes(o.total_bytes),
        fixed_checkpoint_bytes(o.fixed_checkpoint_bytes),
        state_uid(o.state_uid),
        kv_slab(o.kv_slab),
        kv_slot_index(o.kv_slot_index),
        d_page_ids(o.d_page_ids),
        page_ids_cap(o.page_ids_cap),
        host_page_ids(std::move(o.host_page_ids)),
        kda(std::move(o.kda)),
        mla(std::move(o.mla)),
        mtp_mla(std::move(o.mtp_mla)),
        last_hidden(o.last_hidden) {
    o.base = nullptr;
    o.total_bytes = 0;
    o.fixed_checkpoint_bytes = 0;
    o.kv_slab = nullptr;
    o.d_page_ids = nullptr;
    o.page_ids_cap = 0;
    o.last_hidden = nullptr;
  }

  bool IsPaged() const noexcept { return kv_slab != nullptr && d_page_ids != nullptr; }

  void BindPages(std::span<const int32_t> pool_pages, hipStream_t stream = nullptr) {
    if (!IsPaged()) return;
    const int32_t ovf_pid = Glm5NextOverflowGpuPageId(kv_slot_index);
    const size_t n_bind = std::min(pool_pages.size(), host_page_ids.size());
    for (size_t i = 0; i < n_bind; ++i) {
      host_page_ids[i] = EncodeGlm5NextGpuPageId(pool_pages[i], static_cast<uint32_t>(kv_slab->pages_per_segment));
    }
    for (size_t i = n_bind; i < host_page_ids.size(); ++i) {
      host_page_ids[i] = ovf_pid;
    }
    if (stream == nullptr) {
      HIP_OK(hipMemcpy(d_page_ids, host_page_ids.data(), host_page_ids.size() * sizeof(int32_t),
                       hipMemcpyHostToDevice));
    } else {
      HIP_OK(hipMemcpyAsync(d_page_ids, host_page_ids.data(), host_page_ids.size() * sizeof(int32_t),
                            hipMemcpyHostToDevice, stream));
    }
  }

  uint16_t* ResolveMlaKpoolBlockPtr(size_t layer_idx, int blk) const noexcept {
    if (layer_idx >= mla.size()) return nullptr;
    if (!IsPaged()) {
      return mla[layer_idx].idx_kpool_bf16 +
             static_cast<size_t>(blk) * static_cast<size_t>(cfg.geom.index_head_dim);
    }
    const int bpp = kv_slab->kpool_blocks_per_page;
    if (bpp <= 0 || host_page_ids.empty()) return nullptr;
    const int page_idx = std::min(std::max(0, blk / bpp), static_cast<int>(host_page_ids.size()) - 1);
    const int blk_in_page = blk % bpp;
    const int mla_idx = kv_slab->layer_to_mla_idx[layer_idx];
    return kv_slab->HostResolveMlaKpoolBlockPtr(mla_idx, host_page_ids[static_cast<size_t>(page_idx)], blk_in_page);
  }

  uint16_t* ResolveMtpKpoolBlockPtr(size_t m, int blk) const noexcept {
    if (m >= mtp_mla.size()) return nullptr;
    if (!IsPaged()) {
      if (!mtp_mla[m].idx_kpool_bf16) return nullptr;
      return mtp_mla[m].idx_kpool_bf16 +
             static_cast<size_t>(blk) * static_cast<size_t>(cfg.geom.index_head_dim);
    }
    const int bpp = kv_slab->kpool_blocks_per_page;
    if (!kv_slab->has_mtp_kpool || bpp <= 0 || host_page_ids.empty()) return nullptr;
    const auto loc = ResolveGlm5NextKpoolPageLoc(blk, bpp, mtp_mla[m].pos_shift);
    const int page_idx = std::min(std::max(0, loc.page_idx), static_cast<int>(host_page_ids.size()) - 1);
    return kv_slab->HostResolveMtpKpoolBlockPtr(static_cast<int>(m), host_page_ids[static_cast<size_t>(page_idx)],
                                                loc.blk_in_page);
  }

  void TransferKdaCheckpoint(uint8_t* host_buf, size_t nbytes, bool restore, hipStream_t stream = nullptr) const {
    if (!IsPaged() || !host_buf || nbytes == 0) return;
    const hipMemcpyKind kind = restore ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost;
    if (nbytes == fixed_checkpoint_bytes) {
      if (restore) HIP_OK(hipMemcpyAsync(base, host_buf, nbytes, kind, stream));
      else HIP_OK(hipMemcpyAsync(host_buf, base, nbytes, kind, stream));
      HIP_OK(hipStreamSynchronize(stream));
      return;
    }
    const auto& g = cfg.geom;
    const size_t conv_bytes = CheckedMul3(static_cast<size_t>(std::max(0, g.kda_short_conv_kernel - 1)),
                                          CheckedMulBytes(3u, static_cast<size_t>(g.KdaProjWidth())), sizeof(float));
    const size_t kda_s_bytes = CheckedMul4(static_cast<size_t>(g.kda_num_heads), static_cast<size_t>(g.kda_head_dim),
                                           static_cast<size_t>(g.kda_head_dim), sizeof(uint16_t));
    const size_t tail_bytes =
        CheckedMul3(static_cast<size_t>(g.index_kpool), static_cast<size_t>(g.index_head_dim), sizeof(float));
    const size_t hidden_bytes = CheckedMulBytes(static_cast<size_t>(g.hidden_size), sizeof(float));
    size_t off = 0;
    auto xfer = [&](void* dev, size_t sz) {
      if (sz == 0) return;
      if (off + sz > nbytes) throw std::invalid_argument("glm5_next paged state: KDA checkpoint size mismatch");
      if (restore) HIP_OK(hipMemcpyAsync(dev, host_buf + off, sz, kind, stream));
      else HIP_OK(hipMemcpyAsync(host_buf + off, dev, sz, kind, stream));
      off += sz;
    };
    for (size_t l = 0; l < cfg.layer_types.size(); ++l) {
      if (cfg.layer_types[l] == LayerKind::kLinearKda) {
        xfer(kda[l].conv_state, conv_bytes);
        xfer(kda[l].recurrent_state_bf16, kda_s_bytes);
      } else {
        xfer(mla[l].idx_tail_k, tail_bytes);
        xfer(mla[l].idx_tail_gate, tail_bytes);
      }
    }
    const bool share_mtp_idx = g.index_share_for_mtp_iteration && (last_mla_layer >= 0);
    if (!share_mtp_idx) {
      for (size_t m = 0; m < mtp_mla.size(); ++m) {
        xfer(mtp_mla[m].idx_tail_k, tail_bytes);
        xfer(mtp_mla[m].idx_tail_gate, tail_bytes);
      }
    }
    xfer(last_hidden, hidden_bytes);
    HIP_OK(hipStreamSynchronize(stream));
  }

  static void CopyToHost(void* to, const void* from, size_t n) {
    HIP_OK(hipMemcpy(to, from, n, hipMemcpyDeviceToHost));
  }
  static void CopyFromHost(void* to, const void* from, size_t n) {
    HIP_OK(hipMemcpy(to, from, n, hipMemcpyHostToDevice));
  }

  void Reset(hipStream_t stream = nullptr) {
    if (IsPaged()) {
      if (base && fixed_checkpoint_bytes > 0) HIP_OK(hipMemsetAsync(base, 0, fixed_checkpoint_bytes, stream));
      const int32_t ovf_pid = Glm5NextOverflowGpuPageId(kv_slot_index);
      std::fill(host_page_ids.begin(), host_page_ids.end(), ovf_pid);
      if (d_page_ids && !host_page_ids.empty()) {
        HIP_OK(hipMemcpyAsync(d_page_ids, host_page_ids.data(), host_page_ids.size() * sizeof(int32_t),
                              hipMemcpyHostToDevice, stream));
      }
    } else if (base && total_bytes > 0) {
      HIP_OK(hipMemsetAsync(base, 0, total_bytes, stream));
    }
    pos = 0;
    mtp_warmed_pos = 0;
  }

  void Release() noexcept {
    if (base) {
      (void)hipFree(base);
      base = nullptr;
    }
    total_bytes = 0;
    fixed_checkpoint_bytes = 0;
    d_page_ids = nullptr;
    page_ids_cap = 0;
    last_hidden = nullptr;
  }
};

// Exact device-side snapshot of KDA conv + BF16 recurrent states, DSA rolling tail blocks + consecutive
// kpool rows (trunk + unshared MTP) for bit-exact multi-step (spec <= 3, T <= 4) MTP speculative rollback
// AND zero-replay per-step verify snapshots (steps 0, 1, 2 -> restores partial rejection in <1 ms without trunk replay!).
struct Glm5NextKdaRollbackBuffer : Glm5NextRollbackLayout {
  uint8_t* base = nullptr;
  int saved_pos = 0;
  int saved_mtp_warmed_pos = 0;
  int saved_tail_block = 0;
  int saved_max_blocks = 1;
  int saved_mtp_block = 0;
  bool has_full_capture = false;

  Glm5NextKdaRollbackBuffer() = default;
  explicit Glm5NextKdaRollbackBuffer(const Glm5NextConfig& cfg, int max_drafts = kMaxDraftTokens)
      : Glm5NextRollbackLayout(cfg, max_drafts) {
    if (total_bytes > 0) HIP_OK(hipMalloc(&base, total_bytes));
  }
  ~Glm5NextKdaRollbackBuffer() {
    if (base) (void)hipFree(base);
  }
  Glm5NextKdaRollbackBuffer(const Glm5NextKdaRollbackBuffer&) = delete;
  Glm5NextKdaRollbackBuffer& operator=(const Glm5NextKdaRollbackBuffer&) = delete;

  float* VerifyKdaConvPtr(int step_idx, size_t layer_idx) const noexcept {
    if (step_idx != 0 || layer_idx >= layer_to_kda_idx.size() || !base) return nullptr;
    const int ki = layer_to_kda_idx[layer_idx];
    if (ki < 0 || conv_bytes == 0) return nullptr;
    const size_t off = verify_snap_offset + static_cast<size_t>(ki) * per_kda_bytes;
    return reinterpret_cast<float*>(base + off);
  }

  uint16_t* VerifyKdaStatePtr(int step_idx, size_t layer_idx) const noexcept {
    if (step_idx != 0 || layer_idx >= layer_to_kda_idx.size() || !base) return nullptr;
    const int ki = layer_to_kda_idx[layer_idx];
    if (ki < 0) return nullptr;
    const size_t off = verify_snap_offset + static_cast<size_t>(ki) * per_kda_bytes + Align256(conv_bytes);
    return reinterpret_cast<uint16_t*>(base + off);
  }

  float* VerifyKdaRawQkvBasePtr(size_t layer_idx) const noexcept {
    if (replay_steps <= 0 || layer_idx >= layer_to_kda_idx.size() || !base) return nullptr;
    const int ki = layer_to_kda_idx[layer_idx];
    if (ki < 0) return nullptr;
    const size_t off = verify_kda_replay_offset + static_cast<size_t>(ki) * per_kda_replay_bytes;
    return reinterpret_cast<float*>(base + off);
  }

  uint8_t* VerifyKdaReplayBasePtr(size_t layer_idx) const noexcept {
    if (replay_steps <= 0 || layer_idx >= layer_to_kda_idx.size() || !base) return nullptr;
    const int ki = layer_to_kda_idx[layer_idx];
    if (ki < 0) return nullptr;
    const size_t off = verify_kda_replay_offset + static_cast<size_t>(ki) * per_kda_replay_bytes +
                       static_cast<size_t>(replay_steps) * kda_raw_qkv_stride;
    return base + off;
  }

  uint8_t* VerifyMlaBasePtr(size_t layer_idx) const noexcept {
    if (layer_idx >= layer_to_mla_idx.size() || !base) return nullptr;
    const int mi = layer_to_mla_idx[layer_idx];
    if (mi < 0) return nullptr;
    const size_t off = verify_mla_offset + static_cast<size_t>(mi) * per_mla_bytes;
    return base + off;
  }

  void CaptureVerifyMlaStep(int step_idx, size_t layer_idx, const Glm5NextDeviceState& st,
                            hipStream_t stream = nullptr) const {
    if (step_idx < 0 || step_idx >= max_drafts_cap || layer_idx >= layer_to_mla_idx.size()) return;
    const int mi = layer_to_mla_idx[layer_idx];
    if (mi < 0) return;
    const auto& m = st.mla[layer_idx];
    size_t off = verify_mla_offset + static_cast<size_t>(step_idx) * verify_mla_step_stride +
                 static_cast<size_t>(mi) * per_mla_bytes;
    HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_k, tail_bytes, hipMemcpyDeviceToDevice, stream));
    off += Align256(tail_bytes);
    HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_gate, tail_bytes, hipMemcpyDeviceToDevice, stream));
    off += Align256(tail_bytes);
    for (int bi = 0; bi < n_saved_blocks; ++bi) {
      const int blk = std::min(saved_tail_block + bi, saved_max_blocks - 1);
      HIP_OK(hipMemcpyAsync(base + off, st.ResolveMlaKpoolBlockPtr(layer_idx, blk), pool_row_bytes,
                            hipMemcpyDeviceToDevice, stream));
      off += Align256(pool_row_bytes);
    }
  }

  // Host-visible direct restore for step_idx == 0 (all drafts rejected -> pure step-0 snapshot copy);
  // step_idx >= 1 replays KDA steps 1..step_idx on GPU via Glm5NextRestoreVerifyStepGpu.
  void RestoreVerifyStep(int step_idx, Glm5NextDeviceState& st, const float* trunk_h_at_step,
                         hipStream_t stream = nullptr) const {
    if (step_idx < 0 || step_idx >= max_drafts_cap) {
      throw std::invalid_argument("glm5_next rollback: verify step_idx out of range");
    }
    if (step_idx != 0 && !kda_layers.empty()) {
      throw std::logic_error("glm5_next rollback: step_idx > 0 requires Glm5NextRestoreVerifyStepGpu replay");
    }
    st.pos = saved_pos + step_idx + 1;
    size_t off = verify_snap_offset;
    for (size_t l : kda_layers) {
      if (conv_bytes > 0) {
        HIP_OK(hipMemcpyAsync(st.kda[l].conv_state, base + off, conv_bytes, hipMemcpyDeviceToDevice, stream));
      }
      off += Align256(conv_bytes);
      HIP_OK(hipMemcpyAsync(st.kda[l].recurrent_state_bf16, base + off, state_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(state_bytes);
    }
    size_t moff = verify_mla_offset + static_cast<size_t>(step_idx) * verify_mla_step_stride;
    for (size_t l : mla_layers) {
      auto& m = st.mla[l];
      HIP_OK(hipMemcpyAsync(m.idx_tail_k, base + moff, tail_bytes, hipMemcpyDeviceToDevice, stream));
      moff += Align256(tail_bytes);
      HIP_OK(hipMemcpyAsync(m.idx_tail_gate, base + moff, tail_bytes, hipMemcpyDeviceToDevice, stream));
      moff += Align256(tail_bytes);
      for (int bi = 0; bi < n_saved_blocks; ++bi) {
        const int blk = std::min(saved_tail_block + bi, saved_max_blocks - 1);
        if (blk >= saved_pos / kpool) {
          HIP_OK(hipMemcpyAsync(st.ResolveMlaKpoolBlockPtr(l, blk), base + moff, pool_row_bytes,
                                hipMemcpyDeviceToDevice, stream));
        }
        moff += Align256(pool_row_bytes);
      }
    }
    if (trunk_h_at_step && hidden_bytes > 0) {
      HIP_OK(hipMemcpyAsync(st.last_hidden, trunk_h_at_step, hidden_bytes, hipMemcpyDeviceToDevice, stream));
    }
  }

  // Lightweight pre-draft capture: records metadata + last_hidden (16 KiB) + optional unshared mtp_mla[0] (~4 KiB),
  // skipping the 71.3 MiB KDA/trunk copy because draft_chain never mutates trunk state and partial rejection uses
  // verify_snap_offset captured inside the verify pass!
  void CaptureMtpOnly(const Glm5NextDeviceState& st, hipStream_t stream = nullptr) {
    has_full_capture = false;
    saved_max_blocks = std::max(1, (st.max_ctx + kpool - 1) / kpool);
    saved_pos = st.pos;
    saved_mtp_warmed_pos = st.mtp_warmed_pos;
    saved_tail_block = (st.pos > 0) ? ((st.pos - 1) / kpool) : 0;
    saved_mtp_block = (st.mtp_warmed_pos > 0) ? ((st.mtp_warmed_pos - 1) / kpool) : 0;
    if (save_mtp_idx && !st.mtp_mla.empty() &&
        (st.mtp_mla[0].idx_kpool_bf16 || st.mtp_mla[0].idx_kpool_bf16_segs)) {
      size_t off = mtp_idx_offset;
      const auto& m = st.mtp_mla[0];
      HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_k, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_gate, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      for (int bi = 0; bi < n_saved_blocks; ++bi) {
        const int blk = std::min(saved_mtp_block + bi, saved_max_blocks - 1);
        HIP_OK(hipMemcpyAsync(base + off, st.ResolveMtpKpoolBlockPtr(0, blk), pool_row_bytes,
                              hipMemcpyDeviceToDevice, stream));
        off += Align256(pool_row_bytes);
      }
    }
    HIP_OK(hipMemcpyAsync(base + hidden_offset, st.last_hidden, hidden_bytes, hipMemcpyDeviceToDevice, stream));
  }

  void RestoreMtpOnly(Glm5NextDeviceState& st, hipStream_t stream = nullptr) const {
    st.pos = saved_pos;
    st.mtp_warmed_pos = saved_mtp_warmed_pos;
    if (save_mtp_idx && !st.mtp_mla.empty() &&
        (st.mtp_mla[0].idx_kpool_bf16 || st.mtp_mla[0].idx_kpool_bf16_segs)) {
      size_t off = mtp_idx_offset;
      auto& m = st.mtp_mla[0];
      HIP_OK(hipMemcpyAsync(m.idx_tail_k, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      HIP_OK(hipMemcpyAsync(m.idx_tail_gate, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      for (int bi = 0; bi < n_saved_blocks; ++bi) {
        const int blk = std::min(saved_mtp_block + bi, saved_max_blocks - 1);
        if (blk >= saved_mtp_warmed_pos / kpool) {
          HIP_OK(hipMemcpyAsync(st.ResolveMtpKpoolBlockPtr(0, blk), base + off, pool_row_bytes,
                                hipMemcpyDeviceToDevice, stream));
        }
        off += Align256(pool_row_bytes);
      }
    }
    HIP_OK(hipMemcpyAsync(st.last_hidden, base + hidden_offset, hidden_bytes, hipMemcpyDeviceToDevice, stream));
  }

  void Capture(const Glm5NextDeviceState& st, hipStream_t stream = nullptr) {
    has_full_capture = true;
    saved_max_blocks = std::max(1, (st.max_ctx + kpool - 1) / kpool);
    saved_pos = st.pos;
    saved_mtp_warmed_pos = st.mtp_warmed_pos;
    saved_tail_block = (st.pos > 0) ? ((st.pos - 1) / kpool) : 0;
    saved_mtp_block = (st.mtp_warmed_pos > 0) ? ((st.mtp_warmed_pos - 1) / kpool) : 0;
    size_t off = 0;
    for (size_t l : kda_layers) {
      if (conv_bytes > 0) {
        HIP_OK(hipMemcpyAsync(base + off, st.kda[l].conv_state, conv_bytes, hipMemcpyDeviceToDevice, stream));
      }
      off += Align256(conv_bytes);
      HIP_OK(hipMemcpyAsync(base + off, st.kda[l].recurrent_state_bf16, state_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(state_bytes);
    }
    for (size_t l : mla_layers) {
      const auto& m = st.mla[l];
      HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_k, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_gate, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      for (int bi = 0; bi < n_saved_blocks; ++bi) {
        const int blk = std::min(saved_tail_block + bi, saved_max_blocks - 1);
        HIP_OK(hipMemcpyAsync(base + off, st.ResolveMlaKpoolBlockPtr(l, blk), pool_row_bytes,
                              hipMemcpyDeviceToDevice, stream));
        off += Align256(pool_row_bytes);
      }
    }
    if (save_mtp_idx && !st.mtp_mla.empty() &&
        (st.mtp_mla[0].idx_kpool_bf16 || st.mtp_mla[0].idx_kpool_bf16_segs)) {
      const auto& m = st.mtp_mla[0];
      HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_k, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_gate, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      for (int bi = 0; bi < n_saved_blocks; ++bi) {
        const int blk = std::min(saved_mtp_block + bi, saved_max_blocks - 1);
        HIP_OK(hipMemcpyAsync(base + off, st.ResolveMtpKpoolBlockPtr(0, blk), pool_row_bytes,
                              hipMemcpyDeviceToDevice, stream));
        off += Align256(pool_row_bytes);
      }
    }
    HIP_OK(hipMemcpyAsync(base + hidden_offset, st.last_hidden, hidden_bytes, hipMemcpyDeviceToDevice, stream));
  }

  // Restores ONLY unshared st.mtp_mla[0] indexer state (tail + kpool rows) and copies saved_last_hidden -> dst_prev_h,
  // used on multi-step all-accept when !share_mtp_idx so draft-contaminated kpool/tail rows are cleanly rebuilt.
  void RestoreMtpIdxAndPrevHidden(Glm5NextDeviceState& st, float* dst_prev_h, hipStream_t stream = nullptr) const {
    if (dst_prev_h && hidden_bytes > 0) {
      HIP_OK(hipMemcpyAsync(dst_prev_h, base + hidden_offset, hidden_bytes, hipMemcpyDeviceToDevice, stream));
    }
    if (!save_mtp_idx || st.mtp_mla.empty() ||
        (!st.mtp_mla[0].idx_kpool_bf16 && !st.mtp_mla[0].idx_kpool_bf16_segs)) {
      return;
    }
    size_t off = mtp_idx_offset;
    auto& m = st.mtp_mla[0];
    HIP_OK(hipMemcpyAsync(m.idx_tail_k, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
    off += Align256(tail_bytes);
    HIP_OK(hipMemcpyAsync(m.idx_tail_gate, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
    off += Align256(tail_bytes);
    for (int bi = 0; bi < n_saved_blocks; ++bi) {
      const int blk = std::min(saved_mtp_block + bi, saved_max_blocks - 1);
      if (blk >= saved_mtp_warmed_pos / kpool) {
        HIP_OK(hipMemcpyAsync(st.ResolveMtpKpoolBlockPtr(0, blk), base + off, pool_row_bytes,
                              hipMemcpyDeviceToDevice, stream));
      }
      off += Align256(pool_row_bytes);
    }
    st.mtp_warmed_pos = saved_mtp_warmed_pos;
  }

  void Restore(Glm5NextDeviceState& st, hipStream_t stream = nullptr) const {
    if (!has_full_capture) {
      throw std::logic_error("glm5_next rollback: Restore called without full Capture");
    }
    st.pos = saved_pos;
    st.mtp_warmed_pos = saved_mtp_warmed_pos;
    size_t off = 0;
    for (size_t l : kda_layers) {
      if (conv_bytes > 0) {
        HIP_OK(hipMemcpyAsync(st.kda[l].conv_state, base + off, conv_bytes, hipMemcpyDeviceToDevice, stream));
      }
      off += Align256(conv_bytes);
      HIP_OK(hipMemcpyAsync(st.kda[l].recurrent_state_bf16, base + off, state_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(state_bytes);
    }
    for (size_t l : mla_layers) {
      auto& m = st.mla[l];
      HIP_OK(hipMemcpyAsync(m.idx_tail_k, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      HIP_OK(hipMemcpyAsync(m.idx_tail_gate, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      for (int bi = 0; bi < n_saved_blocks; ++bi) {
        const int blk = std::min(saved_tail_block + bi, saved_max_blocks - 1);
        if (blk >= saved_pos / kpool) {
          HIP_OK(hipMemcpyAsync(st.ResolveMlaKpoolBlockPtr(l, blk), base + off, pool_row_bytes,
                                hipMemcpyDeviceToDevice, stream));
        }
        off += Align256(pool_row_bytes);
      }
    }
    if (save_mtp_idx && !st.mtp_mla.empty() &&
        (st.mtp_mla[0].idx_kpool_bf16 || st.mtp_mla[0].idx_kpool_bf16_segs)) {
      auto& m = st.mtp_mla[0];
      HIP_OK(hipMemcpyAsync(m.idx_tail_k, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      HIP_OK(hipMemcpyAsync(m.idx_tail_gate, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      for (int bi = 0; bi < n_saved_blocks; ++bi) {
        const int blk = std::min(saved_mtp_block + bi, saved_max_blocks - 1);
        if (blk >= saved_mtp_warmed_pos / kpool) {
          HIP_OK(hipMemcpyAsync(st.ResolveMtpKpoolBlockPtr(0, blk), base + off, pool_row_bytes,
                                hipMemcpyDeviceToDevice, stream));
        }
        off += Align256(pool_row_bytes);
      }
    }
    HIP_OK(hipMemcpyAsync(st.last_hidden, base + hidden_offset, hidden_bytes, hipMemcpyDeviceToDevice, stream));
  }
};

// Shared activation + EXL3 workspace for Glm5NextGpuModel prefill/decode/MTP passes.
struct Glm5NextDeviceWorkspace {
  Glm5NextConfig cfg;
  // Only the batch-v1 step scope can opt in. Prefill, prefix snapshots and direct logits use the full head.
  HeadScreenHint head_screen_hint = HeadScreenHint::kExact;
  HeadScreenHint SetHeadScreenHint(HeadScreenHint hint) noexcept {
    const auto previous = head_screen_hint;
    head_screen_hint = hint;
    return previous;
  }
  int max_r = 0;
  int max_logit_rows = 0;
  uint8_t* base = nullptr;
  size_t total_bytes = 0;

  int* d_tokens = nullptr;            // [max(max_r, 32)]
  int* d_argmax = nullptr;            // [max(max_logit_rows, 32)] GPU greedy argmax outputs
  float* d_argmax_prob = nullptr;     // [max(max_logit_rows, 32)] optional GPU top-1 softmax probability
  int d_tokens_cap = 0;
  int d_argmax_prob_cap = 0;
  float* streams_a = nullptr;         // [max_r, hc_mult, H] FP32 (CRUCIBLE_EXACT=1 or decode) / aliased __half* in default prefill
  float* streams_b = nullptr;         // [max_r, hc_mult, H] FP32 (CRUCIBLE_EXACT=1 or decode) / aliased __half* in default prefill
  bool streams_f32_full = true;       // true when streams_a/b hold full max_r * hc_mult * H FP32 elements
  int streams_f32_rows = 0;           // maximum FP32 stream rows that fit in streams_a/b without aliasing overflow
  float* h_pre = nullptr;             // [max_r, hc_mult]
  float* h_post = nullptr;            // [max_r, hc_mult]
  float* h_res = nullptr;             // [max_r, hc_mult * hc_mult]
  float* mhc_raw_part = nullptr;      // [2, max_r, 2*M + M*M] multi-CU K-split dot partials
  float* mhc_inv_rms = nullptr;       // [max_r]
  float* sub_in = nullptr;            // [max_r, H]
  float* sub_norm = nullptr;          // [max_r, H]
  float* sub_out = nullptr;           // [max_r, H]
  float* prev_last_hidden = nullptr;  // [max_logit_rows, H] pre-allocated batched MTP prev-hidden staging (zero hipMalloc/step!)
  float* mtp_trunk_h = nullptr;       // [max_r, H] saved collapsed trunk hidden states for MTP warming
  float* mtp_draft_h = nullptr;       // [H] chained Layer-45 post-shared_head_norm hidden for multi-step spec=2..3

  // KDA scratch.
  float* kda_qkv = nullptr;           // [max_r, 3 * kw]
  float* kda_qkv_conv = nullptr;      // [max_r, 3 * kw]
  float* kda_fa = nullptr;            // [max_r, max_kda_rank]
  float* kda_f = nullptr;             // [max_r, kw]
  float* kda_ga = nullptr;            // [max_r, max_kda_rank]
  float* kda_g = nullptr;             // [max_r, kw]
  float* kda_beta = nullptr;          // [max_r, kda_num_heads]
  float* kda_log_decay = nullptr;     // [max_r, kw]
  float* kda_attn_out = nullptr;      // [max_r, kw]

  // MLA + DSA scratch.
  float* mla_q_lora = nullptr;        // [max_r, q_lora_rank]
  float* mla_q = nullptr;             // [max_r, MlaQWidth()]
  float* mla_c_kv = nullptr;          // [max_r, kv_lora_rank]
  float* mla_q_abs = nullptr;         // [mla_chunk, num_heads, kv_lora_rank] batched prefill absorbed Q
  float* mla_o_lat = nullptr;         // [mla_chunk, num_heads, kv_lora_rank] batched prefill latent O
  float* mla_attn_out = nullptr;      // [max_r, MlaVWidth()]
  int mla_prefill_chunk = 1;
  float* dsa_q_idx = nullptr;         // [max_r, IndexerQWidth()]
  float* dsa_weights = nullptr;       // [max_r, index_n_heads]
  float* dsa_k_tmp = nullptr;         // [max_r, index_head_dim]
  float* dsa_gate_tmp = nullptr;      // [max_r, index_head_dim]
  float* dsa_tail_override = nullptr; // [index_head_dim]
  float* dsa_block_scores = nullptr;       // [kGlm5NextDsaScoreBatch * max_blocks]
  size_t dsa_score_stride = 0;             // max_blocks
  Glm5NextDsaRadixScratch* dsa_radix = nullptr;  // 3,088 B (4 KiB reserved, zero-init once) multi-CU radix top-K scratch
  int dsa_sel_stride = 0;                 // aligned history + tail capacity, in IDs
  int* dsa_sel_indices = nullptr;          // [dsa_sel_stride]
  int* dsa_n_sel = nullptr;                // [1] device top-K output count
  int* dsa_sel_indices_batch = nullptr;    // [kGlm5NextDsaScoreBatch * dsa_sel_stride]
  int* dsa_n_sel_batch = nullptr;          // [kGlm5NextDsaScoreBatch]
  int* d_positions = nullptr;              // [max_r]
  int* d_qpos = nullptr;              // [max_r * index_n_heads] device RoPE query positions

  // MLP / MoE / MTP / Logits scratch.
  float* router_logits = nullptr;     // [max_r, n_routed_experts]
  int* topk_ids = nullptr;            // [max_r, top_k]
  float* topk_weights = nullptr;      // [max_r, top_k]
  float* mlp_g = nullptr;             // [max_r, max_inter]
  float* mlp_u = nullptr;             // [max_r, max_inter]
  float* mlp_mid = nullptr;           // [max_r, max_inter]
  // Each launch uses one route. The shared weights and the slots retain the checkpoint geometry.
  Glm5NextMoeRoute moe_route;
  int moe_top_k_cap = 0;
  size_t moe_fp32_part_tk_cap = 0;
  __half* moe_xh_g = nullptr;         // [moe_chunk * top_k, H] direct-packed EXL3 gate input
  __half* moe_xh_u = nullptr;         // [moe_chunk * top_k, H] direct-packed EXL3 up input
  float* moe_part_g = nullptr;        // FP32 decode / aliased as __half* moe_part_g_h for FP16 grouped prefill
  float* moe_part_u = nullptr;        // FP32 decode / aliased as __half* moe_part_u_h for FP16 grouped prefill
  __half* moe_part_g_h = nullptr;     // [moe_chunk * top_k, moe_inter] FP16 grouped MoE gate output
  __half* moe_part_u_h = nullptr;     // [moe_chunk * top_k, moe_inter] FP16 grouped MoE up output
  __half* moe_xh_d = nullptr;         // [moe_chunk * top_k, moe_inter]
  float* moe_part_d = nullptr;        // FP32 decode / aliased as __half* moe_part_d_h for FP16 grouped prefill
  __half* moe_part_d_h = nullptr;     // [moe_chunk * top_k, H] FP16 grouped MoE down output
  int* moe_tok_of_row = nullptr;      // [moe_chunk * top_k]
  int* moe_exp_of_row = nullptr;      // [moe_chunk * top_k]
  int* moe_row_of_tk = nullptr;       // [moe_chunk * top_k]
  Glm5NextMoeWmmaTask* moe_tasks = nullptr;  // [kGlm5NextMaxMoeTasks] (6 slices of kGlm5NextMaxMoeTasksPerBucket)
  int* moe_task_counts = nullptr;            // [6 + 2 * 512]: bucket counts 0..5 + per-expert starts/counts
  Glm5NextMoeDedupBucket* moe_dedup_buckets = nullptr;  // [kGlm5NextMoeDedupMaxBuckets]
  int* moe_dedup_count = nullptr;                       // [1]
  float* moe_shared_out = nullptr;    // [max_r, H]
  float* mtp_cat = nullptr;           // [max_r, 2 * H]
  float* collapse_w = nullptr;        // [hc_mult] = 1 / hc_mult
  float* logits = nullptr;            // [max_logit_rows, vocab]

  Glm5NextExl3Scratch exl3;

  struct DecodeGraphEntry {
    uint64_t state_uid = 0;
    const void* dw_ptr = nullptr;
    const void* snap_ptr = nullptr;
    const void* abl_ptr = nullptr;
    int T = 0;
    bool last_row_only = false;
    hipGraphExec_t exec = nullptr;
    Glm5NextMoeRoute route;  // Capture binds the router arguments and the launch dimensions.
  };
  static constexpr int kMaxDecodeGraphs = 16;
  DecodeGraphEntry decode_graphs[kMaxDecodeGraphs]{};
  int decode_graph_next = 0;
  hipStream_t graph_stream = nullptr;

  hipStream_t EnsureGraphStream() {
    if (!graph_stream) HIP_OK(hipStreamCreate(&graph_stream));
    return graph_stream;
  }

  void ClearDecodeGraphs() noexcept {
    for (int i = 0; i < kMaxDecodeGraphs; ++i) {
      if (decode_graphs[i].exec) {
        (void)hipGraphExecDestroy(decode_graphs[i].exec);
        decode_graphs[i] = DecodeGraphEntry{};
      }
    }
    decode_graph_next = 0;
  }

  hipGraphExec_t FindDecodeGraph(uint64_t uid, const void* dw_p, const void* snap_p, int T,
                                 bool last_row_only, const void* abl_p = nullptr) const noexcept {
    for (int i = 0; i < kMaxDecodeGraphs; ++i) {
      const auto& e = decode_graphs[i];
      if (e.exec && e.state_uid == uid && e.dw_ptr == dw_p && e.snap_ptr == snap_p && e.abl_ptr == abl_p &&
          e.T == T && e.last_row_only == last_row_only && e.route == moe_route) {
        return e.exec;
      }
    }
    return nullptr;
  }

  void StoreDecodeGraph(uint64_t uid, const void* dw_p, const void* snap_p, int T, bool last_row_only,
                        hipGraphExec_t exec, const void* abl_p = nullptr) noexcept {
    const int idx = decode_graph_next;
    decode_graph_next = (decode_graph_next + 1) % kMaxDecodeGraphs;
    if (decode_graphs[idx].exec) (void)hipGraphExecDestroy(decode_graphs[idx].exec);
    decode_graphs[idx] = DecodeGraphEntry{uid, dw_p, snap_p, abl_p, T, last_row_only, exec, moe_route};
  }

  Glm5NextDeviceWorkspace() = default;
  Glm5NextDeviceWorkspace(const Glm5NextConfig& c, int max_rows, int max_ctx, int max_kda_rank = 256,
                          int max_logit_r = 0)
      : cfg(c),
        max_r(std::max(1, max_rows)),
        max_logit_rows(max_logit_r > 0 ? std::min(std::max(1, max_rows), max_logit_r) : std::max(1, max_rows)) {
    const Glm5NextWorkspaceLayout layout(cfg, max_r, max_ctx, max_kda_rank, max_logit_rows, crucible::NumericsExact());
    total_bytes = layout.total_bytes;
    moe_route = {cfg.geom.num_experts_per_tok, cfg.geom.moe_alpha_norm};
    moe_top_k_cap = layout.moe_top_k_cap;
    mla_prefill_chunk = layout.mla_prefill_chunk;
    d_tokens_cap = layout.d_tokens_cap;
    d_argmax_prob_cap = layout.d_argmax_prob_cap;
    streams_f32_full = layout.streams_f32_full;
    streams_f32_rows = layout.streams_f32_rows;
    moe_fp32_part_tk_cap = layout.moe_fp32_part_tk_cap;
    dsa_sel_stride = layout.dsa_sel_stride;
    try {
      HIP_OK(hipMalloc(&base, total_bytes));
      HIP_OK(hipMemset(base, 0, total_bytes));
      collapse_w = reinterpret_cast<float*>(base + layout.o_cw);
      std::vector<float> cw_host(layout.M, 1.0f / static_cast<float>(layout.M));
      HIP_OK(hipMemcpy(collapse_w, cw_host.data(), layout.M * sizeof(float), hipMemcpyHostToDevice));
    } catch (...) {
      Release();
      throw;
    }

    d_tokens = reinterpret_cast<int*>(base + layout.o_tok);
    d_argmax = reinterpret_cast<int*>(base + layout.o_argmax);
    d_argmax_prob = reinterpret_cast<float*>(base + layout.o_argmax_p);
    streams_a = reinterpret_cast<float*>(base + layout.o_sa);
    streams_b = reinterpret_cast<float*>(base + layout.o_sb);
    h_pre = reinterpret_cast<float*>(base + layout.o_hpre);
    h_post = reinterpret_cast<float*>(base + layout.o_hpost);
    h_res = reinterpret_cast<float*>(base + layout.o_hres);
    mhc_raw_part = reinterpret_cast<float*>(base + layout.o_mhc_p);
    mhc_inv_rms = reinterpret_cast<float*>(base + layout.o_mhc_r);
    sub_in = reinterpret_cast<float*>(base + layout.o_sin);
    sub_norm = reinterpret_cast<float*>(base + layout.o_snorm);
    sub_out = reinterpret_cast<float*>(base + layout.o_sout);
    prev_last_hidden = reinterpret_cast<float*>(base + layout.o_plh);
    mtp_trunk_h = reinterpret_cast<float*>(base + layout.o_mtph);
    mtp_draft_h = reinterpret_cast<float*>(base + layout.o_mtpdh);

    kda_qkv = reinterpret_cast<float*>(base + layout.o_kqkv);
    kda_qkv_conv = reinterpret_cast<float*>(base + layout.o_kqkv_c);
    kda_fa = reinterpret_cast<float*>(base + layout.o_kfa);
    kda_f = reinterpret_cast<float*>(base + layout.o_kf);
    kda_ga = reinterpret_cast<float*>(base + layout.o_kga);
    kda_g = reinterpret_cast<float*>(base + layout.o_kg);
    kda_beta = reinterpret_cast<float*>(base + layout.o_kb);
    kda_log_decay = reinterpret_cast<float*>(base + layout.o_kld);
    kda_attn_out = reinterpret_cast<float*>(base + layout.o_kout);

    mla_q_lora = reinterpret_cast<float*>(base + layout.o_mq_lo);
    mla_q = reinterpret_cast<float*>(base + layout.o_mq);
    mla_c_kv = reinterpret_cast<float*>(base + layout.o_mckv);
    mla_q_abs = reinterpret_cast<float*>(base + layout.o_mqabs);
    mla_o_lat = reinterpret_cast<float*>(base + layout.o_molat);
    mla_attn_out = reinterpret_cast<float*>(base + layout.o_mout);
    dsa_q_idx = reinterpret_cast<float*>(base + layout.o_dq);
    dsa_weights = reinterpret_cast<float*>(base + layout.o_dw);
    dsa_k_tmp = reinterpret_cast<float*>(base + layout.o_dk);
    dsa_gate_tmp = reinterpret_cast<float*>(base + layout.o_dg);
    dsa_tail_override = reinterpret_cast<float*>(base + layout.o_dto);
    dsa_block_scores = reinterpret_cast<float*>(base + layout.o_dbs);
    dsa_score_stride = layout.max_blocks;
    dsa_radix = reinterpret_cast<Glm5NextDsaRadixScratch*>(base + layout.o_drad);
    dsa_sel_indices = reinterpret_cast<int*>(base + layout.o_dsel);
    dsa_n_sel = reinterpret_cast<int*>(base + layout.o_dns);
    dsa_sel_indices_batch = reinterpret_cast<int*>(base + layout.o_dselb);
    dsa_n_sel_batch = reinterpret_cast<int*>(base + layout.o_dnsb);
    d_positions = reinterpret_cast<int*>(base + layout.o_pos);
    d_qpos = reinterpret_cast<int*>(base + layout.o_qpos);

    router_logits = reinterpret_cast<float*>(base + layout.o_rlog);
    topk_ids = reinterpret_cast<int*>(base + layout.o_tkid);
    topk_weights = reinterpret_cast<float*>(base + layout.o_tkw);
    mlp_g = reinterpret_cast<float*>(base + layout.o_mg);
    mlp_u = reinterpret_cast<float*>(base + layout.o_mu);
    mlp_mid = reinterpret_cast<float*>(base + layout.o_mmid);
    moe_xh_g = reinterpret_cast<__half*>(base + layout.o_mxhg);
    moe_xh_u = reinterpret_cast<__half*>(base + layout.o_mxhu);
    moe_part_g = reinterpret_cast<float*>(base + layout.o_mpartg);
    moe_part_u = reinterpret_cast<float*>(base + layout.o_mpartu);
    moe_part_g_h = reinterpret_cast<__half*>(base + layout.o_mpartg);
    moe_part_u_h = reinterpret_cast<__half*>(base + layout.o_mpartu);
    moe_xh_d = reinterpret_cast<__half*>(base + layout.o_mxhd);
    moe_part_d = reinterpret_cast<float*>(base + layout.o_mpartd);
    moe_part_d_h = reinterpret_cast<__half*>(base + layout.o_mpartd);
    moe_tok_of_row = reinterpret_cast<int*>(base + layout.o_mtor);
    moe_exp_of_row = reinterpret_cast<int*>(base + layout.o_meor);
    moe_row_of_tk = reinterpret_cast<int*>(base + layout.o_mrot);
    moe_tasks = reinterpret_cast<Glm5NextMoeWmmaTask*>(base + layout.o_mtasks);
    moe_task_counts = reinterpret_cast<int*>(base + layout.o_mtcnts);
    moe_dedup_buckets = reinterpret_cast<Glm5NextMoeDedupBucket*>(base + layout.o_mdedup_b);
    moe_dedup_count = reinterpret_cast<int*>(base + layout.o_mdedup_n);
    moe_shared_out = reinterpret_cast<float*>(base + layout.o_msh);
    mtp_cat = reinterpret_cast<float*>(base + layout.o_mcat);
    logits = reinterpret_cast<float*>(base + layout.o_log);

    exl3.max_io = layout.max_io;
    exl3.max_in_io = layout.max_non_vocab_io;
    exl3.partial_elems = layout.exl3_partial_elems;
    exl3.xh_packed_elems = layout.xh_packed_elems;
    exl3.half_copy_elems = layout.half_copy_elems;
    exl3.exl3_r = layout.exl3_r;
    exl3.half_desc_max_items = layout.half_desc_max_items;
    exl3.xh = reinterpret_cast<__half*>(base + layout.o_exh);
    exl3.xh_packed = reinterpret_cast<__half*>(base + layout.o_exhp);
    exl3.half_copy = (layout.half_copy_elems > 0u) ? reinterpret_cast<__half*>(base + layout.o_ehc) : nullptr;
    exl3.half_desc = (layout.half_desc_max_items > 0) ? reinterpret_cast<void*>(base + layout.o_ehd) : nullptr;
    exl3.partial = reinterpret_cast<float*>(base + layout.o_epart);
    exl3.done = reinterpret_cast<unsigned*>(base + layout.o_edone);
  }

  ~Glm5NextDeviceWorkspace() { Release(); }
  Glm5NextDeviceWorkspace(const Glm5NextDeviceWorkspace&) = delete;
  Glm5NextDeviceWorkspace& operator=(const Glm5NextDeviceWorkspace&) = delete;

  void Release() noexcept {
    ClearDecodeGraphs();
    if (graph_stream) {
      (void)hipStreamDestroy(graph_stream);
      graph_stream = nullptr;
    }
    if (base) {
      (void)hipFree(base);
      base = nullptr;
    }
    streams_f32_full = true;
    streams_f32_rows = 0;
    total_bytes = 0;
  }
};

}  // namespace crucible::glm5next
