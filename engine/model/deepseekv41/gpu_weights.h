// 3-arena HIP device weight allocator and bounded-staging streaming checkpoint uploader for deepseek_v41.
// Streams validated safetensors (dense BF16/F16/F32 and EXL3 mul1 K=1..8 + wo_a.slice.{0..7} + optional DSpark
// mtp.0..2) into 256B-aligned UMA arenas while keeping Engram embedding rows strictly on host NVMe.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../exl3/host_exl3.h"
#include "../../exl3/safetensors.h"
#include "../../gfx1151/common.h"
#include "arena_plan.h"
#include "config.h"
#include "device_layout.h"
#include "draft_overlay.h"
#include "engram_reader.h"
#include "expert_store.h"
#include "stream_loader.h"
#include "moe_widths.h"

namespace crucible::deepseekv41 {

struct Dsv41DeviceArena {
  uint8_t* base = nullptr;
  size_t capacity = 0;
  size_t offset = 0;

  Dsv41DeviceArena() = default;
  explicit Dsv41DeviceArena(size_t bytes) : capacity(static_cast<size_t>(AlignUp256(bytes))), offset(0) {
    if (capacity > 0) HIP_OK(hipMalloc(&base, capacity));
  }
  ~Dsv41DeviceArena() { Release(); }

  Dsv41DeviceArena(const Dsv41DeviceArena&) = delete;
  Dsv41DeviceArena& operator=(const Dsv41DeviceArena&) = delete;
  Dsv41DeviceArena(Dsv41DeviceArena&& o) noexcept : base(o.base), capacity(o.capacity), offset(o.offset) {
    o.base = nullptr;
    o.capacity = 0;
    o.offset = 0;
  }
  Dsv41DeviceArena& operator=(Dsv41DeviceArena&& o) noexcept {
    if (this != &o) {
      Release();
      base = o.base;
      capacity = o.capacity;
      offset = o.offset;
      o.base = nullptr;
      o.capacity = 0;
      o.offset = 0;
    }
    return *this;
  }

  void Release() noexcept {
    if (base) {
      HIP_OK_CLEANUP(hipFree(base));
      base = nullptr;
    }
    capacity = 0;
    offset = 0;
  }

  uint8_t* AllocBytes(size_t n) {
    const size_t aligned = static_cast<size_t>(AlignUp256(n));
    if (aligned > capacity - offset) {
      throw std::runtime_error("deepseek_v41: Dsv41DeviceArena capacity exceeded");
    }
    uint8_t* p = base + offset;
    offset += aligned;
    return p;
  }

  template <class T>
  T* UploadVector(const std::vector<T>& host) {
    if (host.empty()) return nullptr;
    const size_t bytes = static_cast<size_t>(CheckedMul(host.size(), sizeof(T), "arena_upload_vec"));
    uint8_t* dst = AllocBytes(bytes);
    HIP_OK(hipMemcpy(dst, host.data(), bytes, hipMemcpyHostToDevice));
    return reinterpret_cast<T*>(dst);
  }
};

struct Dsv41DeviceCompressor {
  int ratio = 0;
  Dsv41DeviceLinear wkv;
  Dsv41DeviceLinear wgate;
  const float* norm_weight = nullptr;
};

struct Dsv41DeviceIndexer {
  bool owns_k = false;
  Dsv41DeviceLinear wq_b;
  Dsv41DeviceLinear weights_proj;
  Dsv41DeviceLinear wk;
  const float* k_norm = nullptr;
};

struct Dsv41DeviceEngramLayer {
  int layer_id = -1;
  int slot_idx = -1;
  Dsv41DeviceLinear wkv;
  const float* q_weight = nullptr;
  const float* k_weight = nullptr;
};

struct Dsv41DeviceLayerWeights {
  int layer_id = 0;
  int compress_ratio = 0;
  bool is_kv_source = false;
  bool is_index_source = false;
  bool has_engram = false;
  Dsv41MoeWidths moe_widths;
  bool all_experts_exl3 = false;
  bool all_experts_dense = false;

  const float* attn_norm = nullptr;
  const float* ffn_norm = nullptr;
  const float* hc_attn_fn = nullptr;
  const float* hc_attn_base = nullptr;
  const float* hc_attn_scale = nullptr;
  const float* hc_ffn_fn = nullptr;
  const float* hc_ffn_base = nullptr;
  const float* hc_ffn_scale = nullptr;

  const float* attn_sink = nullptr;
  Dsv41DeviceLinear wq_a;
  const float* q_norm = nullptr;
  Dsv41DeviceLinear wq_b;
  Dsv41DeviceLinear wkv;
  const float* kv_norm = nullptr;
  std::vector<Dsv41DeviceLinear> wo_a_groups;
  const Dsv41DeviceLinear* d_wo_a_groups = nullptr;  // device-resident table [o_groups]
  int wo_a_exl3_k = 0;                               // >0 when all wo_a slices share EXL3 K
  Dsv41DeviceLinear wo_b;

  Dsv41DeviceCompressor compressor;
  Dsv41DeviceIndexer indexer;
  Dsv41DeviceEngramLayer engram;

  Dsv41DeviceLinear gate_proj;
  const float* gate_bias = nullptr;
  const float* gate_bias_vl = nullptr;
  std::vector<Dsv41DeviceExpert> experts;
  const Dsv41DeviceExpert* d_experts = nullptr;  // device-resident table [n_routed_experts]
  Dsv41DeviceExpert shared_expert;
};

struct Dsv41DeviceDsparkLayer {
  int mtp_idx = 0;
  Dsv41MoeWidths moe_widths;
  bool all_experts_exl3 = false;
  bool all_experts_dense = false;
  const float* attn_norm = nullptr;
  const float* ffn_norm = nullptr;
  const float* hc_attn_fn = nullptr;
  const float* hc_attn_base = nullptr;
  const float* hc_attn_scale = nullptr;
  const float* hc_ffn_fn = nullptr;
  const float* hc_ffn_base = nullptr;
  const float* hc_ffn_scale = nullptr;

  const float* attn_sink = nullptr;
  Dsv41DeviceLinear wq_a;
  const float* q_norm = nullptr;
  Dsv41DeviceLinear wq_b;
  Dsv41DeviceLinear wkv;
  const float* kv_norm = nullptr;
  std::vector<Dsv41DeviceLinear> wo_a_groups;
  const Dsv41DeviceLinear* d_wo_a_groups = nullptr;  // device-resident table [o_groups]
  int wo_a_exl3_k = 0;                               // >0 when all wo_a slices share EXL3 K
  Dsv41DeviceLinear wo_b;

  Dsv41DeviceLinear gate_proj;
  const float* gate_bias = nullptr;
  std::vector<Dsv41DeviceExpert> experts;
  const Dsv41DeviceExpert* d_experts = nullptr;
  Dsv41DeviceExpert shared_expert;
};

struct Dsv41DeviceDsparkWeights {
  bool loaded = false;
  int n_routed_experts = 0;
  int topk = 0;
  Dsv41DeviceLinear main_proj;
  const float* main_norm = nullptr;
  std::vector<Dsv41DeviceDsparkLayer> layers;
  const float* final_norm = nullptr;
  const float* markov_w1_f32 = nullptr;     // [vocab_size, markov_rank] (when F32/F16)
  const uint16_t* markov_w1_bf16 = nullptr; // [vocab_size, markov_rank] (native BF16)
  Dsv41DeviceLinear markov_w2;              // [markov_rank -> vocab_size]
  Dsv41DeviceLinear confidence_proj;     // [hidden_size + markov_rank -> 1]
  bool has_confidence = false;
};

struct Dsv41DeviceWeights {
  DeepseekV41Config cfg;
  // 3-arena UMA layout:
  //   arena0_moe_layers: one contiguous allocation per backbone + optional MTP layer's routed experts
  //   arena1_attn_head: all attention, shared experts, compressor, indexer, engram wkv, lm_head, DSpark linears
  //   arena2_small_embed: BF16 embed, norms, HC weights, router weights, d_experts tables, markov_w1
  std::vector<Dsv41DeviceArena> arena0_moe_layers;
  Dsv41DeviceArena arena1_attn_head;
  Dsv41DeviceArena arena2_small_embed;

  const uint16_t* embed_bf16 = nullptr;  // [vocab_size, hidden_size] BF16
  const float* norm_weight = nullptr;    // [hidden_size]
  Dsv41DeviceLinear head;

  std::vector<Dsv41DeviceLayerWeights> layers;
  Dsv41DeviceDsparkWeights dspark;

  // Strictly host NVMe-streamed Engram table (zero GPU VRAM!).
  EngramSsdTable engram_table;
  // Compressed token map for the states that this model creates. The loader leaves it empty: the map comes from
  // tokenizer.json through set_engram_token_map, and an empty map refuses requests (EngramHashState::Ready).
  std::vector<int> engram_token_map;
  Dsv41StreamStats stream_stats;

  // Optional runtime routed-expert cache (--dsv41-expert-cache). Null means all routed
  // experts stay resident in arena0_moe_layers as before.
  std::unique_ptr<Dsv41ExpertStore> expert_store;
  // Verified SHA-256 of loaded --draft-overlay (empty when using base checkpoint DSpark weights).
  std::string draft_overlay_sha256;

  size_t AllocationCount() const noexcept {
    return arena0_moe_layers.size() + (arena1_attn_head.base ? 1u : 0u) + (arena2_small_embed.base ? 1u : 0u);
  }
};

namespace gpu_weights_detail {

inline size_t AlignSz(size_t n) { return static_cast<size_t>(AlignUp256(n)); }

inline size_t LinearArenaBytes(auto& ck, const std::string& prefix, int in_dim, int out_dim) {
  const std::string trellis_name = prefix + ".trellis";
  if (ck.Has(trellis_name)) {
    const st::TensorInfo& ti = ck.Info(trellis_name);
    const int k = crucible::exl3_host::WidthCodeFromTrellisWords(ti.shape[2]);
    const size_t n_tiles = static_cast<size_t>(in_dim / 16) * static_cast<size_t>(out_dim / 16);
    const size_t tile_bytes = n_tiles * static_cast<size_t>(crucible::TileDwords(k)) * sizeof(uint32_t);
    return AlignSz(tile_bytes) + AlignSz(static_cast<size_t>(in_dim) * sizeof(uint16_t)) +
           AlignSz(static_cast<size_t>(out_dim) * sizeof(uint16_t));
  }
  const size_t elems = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
  const std::string wname = prefix + ".weight";
  if (ck.Info(wname).dtype == "F8_E4M3") return PlanDsv41Fp8Bytes(in_dim, out_dim);
  if (ck.Info(wname).dtype == "F16") {
    return AlignSz(elems * sizeof(uint16_t));
  }
  return AlignSz(elems * sizeof(float));
}

inline size_t LinearAltArenaBytes(auto& ck, const std::string& p1, const std::string& p2, int in_dim,
                                  int out_dim) {
  if (ck.Has(p1 + ".trellis") || ck.Has(p1 + ".weight")) return LinearArenaBytes(ck, p1, in_dim, out_dim);
  return LinearArenaBytes(ck, p2, in_dim, out_dim);
}

inline Dsv41DeviceLinear PlanLinearUpload(auto& ck, const std::string& prefix, int in_dim, int out_dim,
                                          Dsv41DeviceArena& arena, std::vector<Dsv41UploadOp>& ops) {
  Dsv41DeviceLinear lin;
  lin.in_dim = in_dim;
  lin.out_dim = out_dim;
  const std::string trellis_name = prefix + ".trellis";
  if (ck.Has(trellis_name)) {
    const st::TensorInfo& ti = ck.Info(trellis_name);
    const int k = crucible::exl3_host::WidthCodeFromTrellisWords(ti.shape[2]);
    const size_t n_tiles = static_cast<size_t>(in_dim / 16) * static_cast<size_t>(out_dim / 16);
    const size_t tile_bytes = n_tiles * static_cast<size_t>(crucible::TileDwords(k)) * sizeof(uint32_t);
    uint8_t* dst_tiles = arena.AllocBytes(tile_bytes);
    uint8_t* dst_in = arena.AllocBytes(static_cast<size_t>(in_dim) * sizeof(uint16_t));
    uint8_t* dst_out = arena.AllocBytes(static_cast<size_t>(out_dim) * sizeof(uint16_t));
    ops.push_back(MakeDsv41Exl3TrellisOp(ck, trellis_name, dst_tiles, in_dim, out_dim, k));
    ops.push_back(MakeDsv41ToF16Op(ck, prefix + ".suh", dst_in, static_cast<size_t>(in_dim)));
    ops.push_back(MakeDsv41ToF16Op(ck, prefix + ".svh", dst_out, static_cast<size_t>(out_dim)));
    lin.exl3_k = k;
    lin.tiles = reinterpret_cast<const uint32_t*>(dst_tiles);
    lin.in_scale = reinterpret_cast<const __half*>(dst_in);
    lin.out_scale = reinterpret_cast<const __half*>(dst_out);
    return lin;
  }
  const size_t elems = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
  const std::string wname = prefix + ".weight";
  if (ck.Info(wname).dtype == "F8_E4M3") {
    auto* weights = arena.AllocBytes(elems);
    auto* scales = arena.AllocBytes(elems / 1024);
    ops.push_back(MakeDsv41RawDirectOp(ck, wname, weights, elems));
    ops.push_back(MakeDsv41RawDirectOp(ck, prefix + ".scale", scales, elems / 1024));
    lin.exl3_k = -2;
    lin.weight_fp8 = weights;
    lin.block_scale = scales;
    return lin;
  }
  if (ck.Info(wname).dtype == "F16") {
    uint8_t* dst_w = arena.AllocBytes(elems * sizeof(uint16_t));
    ops.push_back(MakeDsv41ToF16Op(ck, wname, dst_w, elems));
    lin.exl3_k = -1;
    lin.weight_f16 = reinterpret_cast<const __half*>(dst_w);
    return lin;
  }
  uint8_t* dst_w = arena.AllocBytes(elems * sizeof(float));
  ops.push_back(MakeDsv41ToF32Op(ck, wname, dst_w, elems));
  lin.exl3_k = 0;
  lin.weight_f32 = reinterpret_cast<const float*>(dst_w);
  return lin;
}

inline std::vector<Dsv41DeviceLinear> PlanWoA(auto& ck, const std::string& prefix,
                                               const DeepseekV41Geometry& g, Dsv41DeviceArena& arena,
                                               std::vector<Dsv41UploadOp>& ops) {
  const int in = g.OGroupInDim();
  const size_t slice = static_cast<size_t>(g.o_lora_rank) * in;
  std::vector<Dsv41DeviceLinear> groups(g.o_groups);
  if (ck.Has(prefix + ".slice.0.trellis") || ck.Has(prefix + ".slice.0.weight")) {
    for (int j = 0; j < g.o_groups; ++j)
      groups[j] = PlanLinearUpload(ck, prefix + ".slice." + std::to_string(j), in, g.o_lora_rank, arena, ops);
  } else if (ck.Info(prefix + ".weight").dtype == "F8_E4M3") {
    // One pair of contiguous uploads. Each group starts on a scale-row boundary.
    const auto full = PlanLinearUpload(ck, prefix, in, g.OTotalRank(), arena, ops);
    for (int j = 0; j < g.o_groups; ++j) {
      groups[j] = full;
      groups[j].out_dim = g.o_lora_rank;
      groups[j].weight_fp8 += j * slice;
      groups[j].block_scale += j * (slice / 1024);
    }
  } else {
    for (int j = 0; j < g.o_groups; ++j) {
      auto* dst = arena.AllocBytes(slice * sizeof(float));
      ops.push_back(MakeDsv41SliceToF32Op(ck, prefix + ".weight", dst, slice, j * slice));
      groups[j].in_dim = in;
      groups[j].out_dim = g.o_lora_rank;
      groups[j].weight_f32 = reinterpret_cast<const float*>(dst);
    }
  }
  return groups;
}

inline Dsv41DeviceLinear PlanLinearAltUpload(auto& ck, const std::string& p1, const std::string& p2,
                                             int in_dim, int out_dim, Dsv41DeviceArena& arena,
                                             std::vector<Dsv41UploadOp>& ops) {
  if (ck.Has(p1 + ".trellis") || ck.Has(p1 + ".weight")) {
    return PlanLinearUpload(ck, p1, in_dim, out_dim, arena, ops);
  }
  return PlanLinearUpload(ck, p2, in_dim, out_dim, arena, ops);
}

inline const float* PlanF32Upload(auto& ck, const std::string& name, size_t elems, Dsv41DeviceArena& arena,
                                  std::vector<Dsv41UploadOp>& ops) {
  uint8_t* dst = arena.AllocBytes(elems * sizeof(float));
  ops.push_back(MakeDsv41ToF32Op(ck, name, dst, elems));
  return reinterpret_cast<const float*>(dst);
}

// Only all-EXL3 layers use the routed kernels. A mixed dense layer can
// dispatch a single expert through the ordinary column-major linear path.
inline void PlanExpertStripes(std::vector<Dsv41DeviceExpert>& experts, std::vector<Dsv41UploadOp>& ops,
                              size_t start, size_t stage_bytes) {
  size_t i = start;
  for (auto& ex : experts) {
    for (auto* lin : {&ex.w1, &ex.w2, &ex.w3}) {
      while (i < ops.size() && ops[i].kind != Dsv41UploadOpKind::kExl3Trellis) ++i;
      if (i == ops.size() || ops[i].dst != reinterpret_cast<const uint8_t*>(lin->tiles)) {
        throw std::logic_error("deepseek_v41: routed expert upload does not match its descriptor");
      }
      lin->striped = ops[i++].StripeIfFits(stage_bytes);
    }
  }
}

struct HipPinnedStages {
  struct Slot {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    bool pinned = false;
    std::vector<uint8_t> fallback;
  };
  std::vector<Slot> slots;
  crucible::FatalMode fatal_mode = crucible::FatalMode::kExit;

  HipPinnedStages(int workers, size_t stage_bytes)
      : slots(static_cast<size_t>(std::max(1, workers))), fatal_mode(crucible::CurrentFatalMode()) {
    try {
      for (auto& sl : slots) {
        void* p = nullptr;
        const hipError_t err = hipHostMalloc(&p, stage_bytes, hipHostMallocDefault);
        if (err == hipSuccess && p != nullptr) {
          sl.ptr = static_cast<uint8_t*>(p);
          sl.cap = stage_bytes;
          sl.pinned = true;
        } else {
          // Consume the sticky ROCm error of the failed optional allocation (as in pinned_host_buf.h).
          (void)hipGetLastError();
          sl.fallback.resize(stage_bytes);
          sl.ptr = sl.fallback.data();
          sl.cap = stage_bytes;
          sl.pinned = false;
        }
      }
    } catch (...) {
      Release();
      throw;
    }
  }
  ~HipPinnedStages() { Release(); }
  HipPinnedStages(const HipPinnedStages&) = delete;
  HipPinnedStages& operator=(const HipPinnedStages&) = delete;

  void Release() noexcept {
    for (auto& sl : slots) {
      if (sl.pinned && sl.ptr) {
        HIP_OK_CLEANUP(hipHostFree(sl.ptr));
      }
      sl.ptr = nullptr;
      sl.cap = 0;
      sl.pinned = false;
      sl.fallback.clear();
    }
  }

  uint8_t* StageFor(int worker, size_t need_bytes) {
    crucible::FatalScope fatal_scope(fatal_mode);
    auto& sl = slots[static_cast<size_t>(worker)];
    if (need_bytes <= sl.cap) return sl.ptr;
    if (sl.pinned && sl.ptr) {
      uint8_t* old_ptr = sl.ptr;
      sl.ptr = nullptr;
      sl.cap = 0;
      sl.pinned = false;
      HIP_OK(hipHostFree(old_ptr));
    } else {
      sl.ptr = nullptr;
      sl.cap = 0;
    }
    sl.fallback.resize(need_bytes);
    sl.ptr = sl.fallback.data();
    sl.cap = need_bytes;
    return sl.ptr;
  }
};

struct HipDeviceStreamSink {
  std::vector<hipStream_t> streams;
  crucible::FatalMode fatal_mode = crucible::FatalMode::kExit;

  explicit HipDeviceStreamSink(int workers)
      : streams(static_cast<size_t>(std::max(1, workers)), nullptr), fatal_mode(crucible::CurrentFatalMode()) {
    try {
      for (auto& st : streams) {
        HIP_OK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
      }
    } catch (...) {
      Release();
      throw;
    }
  }
  ~HipDeviceStreamSink() { Release(); }
  HipDeviceStreamSink(const HipDeviceStreamSink&) = delete;
  HipDeviceStreamSink& operator=(const HipDeviceStreamSink&) = delete;

  void Release() noexcept {
    for (auto& st : streams) {
      if (st) {
        HIP_OK_CLEANUP(hipStreamDestroy(st));
        st = nullptr;
      }
    }
  }

  void Copy1D(uint8_t* dst, const uint8_t* src, size_t bytes, int worker) {
    crucible::FatalScope fatal_scope(fatal_mode);
    hipStream_t st = streams[static_cast<size_t>(worker)];
    HIP_OK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, st));
    HIP_OK(hipStreamSynchronize(st));
  }

  void Copy2D(uint8_t* dst, size_t dpitch, const uint8_t* src, size_t spitch, size_t width, size_t height, int worker) {
    crucible::FatalScope fatal_scope(fatal_mode);
    hipStream_t st = streams[static_cast<size_t>(worker)];
    HIP_OK(hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, hipMemcpyHostToDevice, st));
    HIP_OK(hipStreamSynchronize(st));
  }
};

}  // namespace gpu_weights_detail

// Loads a DeepSeek-V4.1 checkpoint (dense and/or EXL3 mul1 K=1..8 + wo_a.slice.{0..7} + optional DSpark mtp.0..2)
// into 3 UMA GPU arenas with <= 64 MiB host staging and POSIX_FADV_DONTNEED eviction.
// Only Engram projections use VRAM. The table stays on NVMe. When expert_stream is enabled the
// main-layer routed experts are served from the NVMe sidecar instead of arena0_moe_layers.
inline Dsv41DeviceWeights LoadDeepseekV41GpuWeights(const std::string& dir, bool include_mtp = true,
                                                    const Dsv41StreamConfig& stream_cfg = {},
                                                    Dsv41ExpertStreamSettings expert_stream = {},
                                                    const std::string& draft_overlay = {},
                                                    const std::string& draft_overlay_sha256 = {},
                                                    bool exact_mode = false) {
  Dsv41DeviceWeights out;
  out.cfg = LoadDeepseekV41Config(dir);
  const DeepseekV41Geometry& g = out.cfg.geom;
  Dsv41DraftOverlay overlay(out.cfg, exact_mode, include_mtp, draft_overlay, draft_overlay_sha256);
  out.draft_overlay_sha256 = overlay.Sha256Hex();
  if (expert_stream.enabled) {
    expert_stream.checkpoint_dir = dir;
    if (expert_stream.store_dir.empty()) expert_stream.store_dir = Dsv41DefaultExpertStoreDir(dir);
  }

  const std::filesystem::path root(dir);
  if (!std::filesystem::exists(root / "model.safetensors.index.json")) {
    throw std::runtime_error("deepseek_v41 gpu_weights: model.safetensors.index.json not found in " + dir);
  }
  st::Checkpoint index(dir);
  Dsv41TensorReader ck(index);
  Dsv41PackValidationSummary valid = ValidateDeepseekV41Pack(ck, out.cfg, include_mtp && !overlay.Loaded());
  out.engram_table = std::move(valid.engram_table);

  using gpu_weights_detail::AlignSz;
  using gpu_weights_detail::LinearAltArenaBytes;
  using gpu_weights_detail::LinearArenaBytes;

  // Pass 1: exact 256B-aligned byte counts for all 3 arenas.
  const int grp_in = g.OGroupInDim();
  const int n_mtp = ((valid.has_dspark || overlay.Loaded()) && include_mtp) ? g.num_nextn_predict_layers : 0;
  std::vector<size_t> arena0_bytes(static_cast<size_t>(g.num_hidden_layers + n_mtp), 0);
  size_t arena1_bytes = 0;
  size_t arena2_bytes = 0;

  arena2_bytes += AlignSz(static_cast<size_t>(g.vocab_size) * static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
  arena2_bytes += AlignSz(static_cast<size_t>(g.hidden_size) * sizeof(float));
  arena1_bytes += LinearAltArenaBytes(ck, "head", "lm_head", g.hidden_size, g.vocab_size);

  for (int layer_idx = 0; layer_idx < g.num_hidden_layers; ++layer_idx) {
    const std::string lp = ck.Has("layers." + std::to_string(layer_idx) + ".attn_norm.weight")
                               ? ("layers." + std::to_string(layer_idx))
                               : ("model.layers." + std::to_string(layer_idx));
    const std::string ap = ck.Has(lp + ".attn.attn_sink") ? (lp + ".attn") : (lp + ".self_attn");
    const std::string fp =
        (ck.Has(lp + ".ffn.gate.weight") || ck.Has(lp + ".ffn.gate.trellis")) ? (lp + ".ffn") : (lp + ".mlp");

    arena2_bytes += AlignSz(static_cast<size_t>(g.hidden_size) * sizeof(float)) * 2u;  // attn_norm, ffn_norm
    arena2_bytes += AlignSz(static_cast<size_t>(g.MixHcDim()) * static_cast<size_t>(g.HcFlatDim()) * sizeof(float)) * 2u;
    arena2_bytes += AlignSz(static_cast<size_t>(g.MixHcDim()) * sizeof(float)) * 2u;
    arena2_bytes += AlignSz(3u * sizeof(float)) * 2u;
    arena2_bytes += AlignSz(static_cast<size_t>(g.num_attention_heads) * sizeof(float));
    arena2_bytes += AlignSz(static_cast<size_t>(g.q_lora_rank) * sizeof(float));
    arena2_bytes += AlignSz(static_cast<size_t>(g.head_dim) * sizeof(float));
    arena2_bytes += LinearArenaBytes(ck, fp + ".gate", g.hidden_size, g.n_routed_experts);
    arena2_bytes += AlignSz(static_cast<size_t>(g.n_routed_experts) * sizeof(float));
    if (ck.Has(fp + ".gate.bias_vl")) {
      arena2_bytes += AlignSz(static_cast<size_t>(g.n_routed_experts) * sizeof(float));
    }
    arena2_bytes += AlignSz(static_cast<size_t>(g.n_routed_experts) * sizeof(Dsv41DeviceExpert));
    arena2_bytes += AlignSz(static_cast<size_t>(g.o_groups) * sizeof(Dsv41DeviceLinear));

    arena1_bytes += LinearArenaBytes(ck, ap + ".wq_a", g.hidden_size, g.q_lora_rank);
    arena1_bytes += LinearArenaBytes(ck, ap + ".wq_b", g.q_lora_rank, g.num_attention_heads * g.head_dim);
    arena1_bytes += LinearArenaBytes(ck, ap + ".wkv", g.hidden_size, g.head_dim);
    if (ck.Has(ap + ".wo_a.slice.0.trellis") || ck.Has(ap + ".wo_a.slice.0.weight")) {
      for (int grp = 0; grp < g.o_groups; ++grp) {
        arena1_bytes += LinearArenaBytes(ck, ap + ".wo_a.slice." + std::to_string(grp), grp_in, g.o_lora_rank);
      }
    } else if (ck.Info(ap + ".wo_a.weight").dtype == "F8_E4M3") {
      arena1_bytes += PlanDsv41Fp8Bytes(grp_in, g.OTotalRank());
    } else {
      arena1_bytes += static_cast<size_t>(g.o_groups) *
                      AlignSz(static_cast<size_t>(g.o_lora_rank) * static_cast<size_t>(grp_in) * sizeof(float));
    }
    arena1_bytes += LinearArenaBytes(ck, ap + ".wo_b", g.OTotalRank(), g.hidden_size);

    if (out.cfg.IsKvSource(layer_idx)) {
      arena1_bytes += LinearArenaBytes(ck, ap + ".compressor.wkv", g.hidden_size, g.head_dim);
      if (out.cfg.CompressRatio(layer_idx) > 1) {
        arena1_bytes += LinearArenaBytes(ck, ap + ".compressor.wgate", g.hidden_size, g.head_dim);
      }
      arena2_bytes += AlignSz(static_cast<size_t>(g.head_dim) * sizeof(float));
    }
    if (out.cfg.IsIndexSource(layer_idx)) {
      arena1_bytes += LinearArenaBytes(ck, ap + ".indexer.wq_b", g.q_lora_rank, g.index_n_heads * g.index_head_dim);
      arena1_bytes += LinearArenaBytes(ck, ap + ".indexer.weights_proj", g.hidden_size, g.index_n_heads);
      if (out.cfg.IsKvSource(layer_idx)) {
        arena1_bytes += LinearArenaBytes(ck, ap + ".indexer.wk", g.head_dim, g.index_head_dim);
        arena2_bytes += AlignSz(static_cast<size_t>(g.index_head_dim) * sizeof(float));
      }
    }
    if (const int slot = out.cfg.EngramSlotIndex(layer_idx); slot >= 0) {
      const auto& p = out.engram_table.Layers()[slot].fp8;
      arena1_bytes += p ? AlignSz(p.rows * p.cols * sizeof(uint16_t))
                        : LinearArenaBytes(ck, lp + ".engram.wkv", g.EngramConcatDim(), g.hidden_size * (g.hc_mult + 1));
      arena2_bytes += AlignSz(static_cast<size_t>(g.hc_mult) * static_cast<size_t>(g.hidden_size) * sizeof(float)) * 2u;
    }

    size_t moe_b = 0;
    for (int e = 0; e < g.n_routed_experts; ++e) {
      const std::string ep = fp + ".experts." + std::to_string(e);
      moe_b += LinearArenaBytes(ck, ep + ".w1", g.hidden_size, g.moe_intermediate_size);
      moe_b += LinearArenaBytes(ck, ep + ".w2", g.moe_intermediate_size, g.hidden_size);
      moe_b += LinearArenaBytes(ck, ep + ".w3", g.hidden_size, g.moe_intermediate_size);
    }
    arena0_bytes[static_cast<size_t>(layer_idx)] = moe_b;

    if (g.n_shared_experts > 0) {
      const int shared_inter = g.moe_intermediate_size * g.n_shared_experts;
      arena1_bytes += LinearArenaBytes(ck, fp + ".shared_experts.w1", g.hidden_size, shared_inter);
      arena1_bytes += LinearArenaBytes(ck, fp + ".shared_experts.w2", shared_inter, g.hidden_size);
      arena1_bytes += LinearArenaBytes(ck, fp + ".shared_experts.w3", g.hidden_size, shared_inter);
    }
  }

  if (n_mtp > 0) {
    auto plan_mtp_arena_bytes = [&](auto& mtp_ck) {
      if (g.dspark_block_size > 1 && (g.dspark_noise_token_id < 0 || g.dspark_noise_token_id >= g.vocab_size)) {
        throw std::invalid_argument("deepseek_v41 gpu_weights: dspark_noise_token_id out of vocab range");
      }
      const int n_taps = std::max<int>(1, static_cast<int>(out.cfg.dspark_target_layer_ids.size()));
      const int dspark_e = g.dspark_n_routed_experts > 0 ? g.dspark_n_routed_experts : g.n_routed_experts;
      arena1_bytes += LinearArenaBytes(mtp_ck, "mtp.0.main_proj", n_taps * g.hidden_size, g.hidden_size);
      arena2_bytes += AlignSz(static_cast<size_t>(g.hidden_size) * sizeof(float));

      for (int m = 0; m < n_mtp; ++m) {
        const std::string mp = "mtp." + std::to_string(m);
        const std::string ap = mp + ".attn";
        const std::string fp = mp + ".ffn";
        arena2_bytes += AlignSz(static_cast<size_t>(g.hidden_size) * sizeof(float)) * 2u;
        arena2_bytes += AlignSz(static_cast<size_t>(g.MixHcDim()) * static_cast<size_t>(g.HcFlatDim()) * sizeof(float)) * 2u;
        arena2_bytes += AlignSz(static_cast<size_t>(g.MixHcDim()) * sizeof(float)) * 2u;
        arena2_bytes += AlignSz(3u * sizeof(float)) * 2u;
        arena2_bytes += AlignSz(static_cast<size_t>(g.num_attention_heads) * sizeof(float));
        arena2_bytes += AlignSz(static_cast<size_t>(g.q_lora_rank) * sizeof(float));
        arena2_bytes += AlignSz(static_cast<size_t>(g.head_dim) * sizeof(float));
        arena2_bytes += LinearArenaBytes(mtp_ck, fp + ".gate", g.hidden_size, dspark_e);
        arena2_bytes += AlignSz(static_cast<size_t>(dspark_e) * sizeof(float));
        arena2_bytes += AlignSz(static_cast<size_t>(dspark_e) * sizeof(Dsv41DeviceExpert));
        arena2_bytes += AlignSz(static_cast<size_t>(g.o_groups) * sizeof(Dsv41DeviceLinear));

        arena1_bytes += LinearArenaBytes(mtp_ck, ap + ".wq_a", g.hidden_size, g.q_lora_rank);
        arena1_bytes += LinearArenaBytes(mtp_ck, ap + ".wq_b", g.q_lora_rank, g.num_attention_heads * g.head_dim);
        arena1_bytes += LinearArenaBytes(mtp_ck, ap + ".wkv", g.hidden_size, g.head_dim);
        if (mtp_ck.Has(ap + ".wo_a.slice.0.trellis") || mtp_ck.Has(ap + ".wo_a.slice.0.weight")) {
          for (int grp = 0; grp < g.o_groups; ++grp) {
            arena1_bytes += LinearArenaBytes(mtp_ck, ap + ".wo_a.slice." + std::to_string(grp), grp_in, g.o_lora_rank);
          }
        } else if (mtp_ck.Info(ap + ".wo_a.weight").dtype == "F8_E4M3") {
          arena1_bytes += PlanDsv41Fp8Bytes(grp_in, g.OTotalRank());
        } else {
          arena1_bytes += static_cast<size_t>(g.o_groups) *
                          AlignSz(static_cast<size_t>(g.o_lora_rank) * static_cast<size_t>(grp_in) * sizeof(float));
        }
        arena1_bytes += LinearArenaBytes(mtp_ck, ap + ".wo_b", g.OTotalRank(), g.hidden_size);

        size_t moe_b = 0;
        for (int e = 0; e < dspark_e; ++e) {
          const std::string ep = fp + ".experts." + std::to_string(e);
          moe_b += LinearArenaBytes(mtp_ck, ep + ".w1", g.hidden_size, g.moe_intermediate_size);
          moe_b += LinearArenaBytes(mtp_ck, ep + ".w2", g.moe_intermediate_size, g.hidden_size);
          moe_b += LinearArenaBytes(mtp_ck, ep + ".w3", g.hidden_size, g.moe_intermediate_size);
        }
        arena0_bytes[static_cast<size_t>(g.num_hidden_layers + m)] = moe_b;

        if (g.n_shared_experts > 0) {
          const int shared_inter = g.moe_intermediate_size * g.n_shared_experts;
          arena1_bytes += LinearArenaBytes(mtp_ck, fp + ".shared_experts.w1", g.hidden_size, shared_inter);
          arena1_bytes += LinearArenaBytes(mtp_ck, fp + ".shared_experts.w2", shared_inter, g.hidden_size);
          arena1_bytes += LinearArenaBytes(mtp_ck, fp + ".shared_experts.w3", g.hidden_size, shared_inter);
        }
      }
      const std::string last = "mtp." + std::to_string(n_mtp - 1);
      arena2_bytes += AlignSz(static_cast<size_t>(g.hidden_size) * sizeof(float));
      if (g.dspark_markov_rank > 0) {
        const std::string w1_name = stream_detail::PickExistingName(mtp_ck, last + ".markov_head.markov_w1.weight",
                                                                    last + ".markov_head.embed.weight");
        const size_t w1_eb = (mtp_ck.Info(w1_name).dtype == "BF16") ? sizeof(uint16_t) : sizeof(float);
        arena2_bytes += AlignSz(static_cast<size_t>(g.vocab_size) * static_cast<size_t>(g.dspark_markov_rank) * w1_eb);
        arena1_bytes += LinearAltArenaBytes(mtp_ck, last + ".markov_head.markov_w2", last + ".markov_head.head",
                                            g.dspark_markov_rank, g.vocab_size);
      }
      if (mtp_ck.Has(last + ".confidence_head.proj.weight") || mtp_ck.Has(last + ".confidence_head.proj.trellis")) {
        arena1_bytes += LinearArenaBytes(mtp_ck, last + ".confidence_head.proj", g.hidden_size + g.dspark_markov_rank, 1);
      }
    };
    if (overlay.Loaded()) plan_mtp_arena_bytes(overlay);
    else plan_mtp_arena_bytes(ck);
  }

  // Release all mmap/read_fds before allocating UMA GPU arenas so host RSS never spikes.
  index.EvictAndReleaseAll();

  // Pass 2: allocate arenas and build deterministic upload ops (zero disk I/O).
  if (expert_stream.enabled) {
    out.expert_store = std::make_unique<Dsv41ExpertStore>(expert_stream, g.num_hidden_layers, g.n_routed_experts,
                                                          g.hidden_size, g.moe_intermediate_size);
  }
  out.arena0_moe_layers.reserve(arena0_bytes.size());
  for (size_t i = 0; i < arena0_bytes.size(); ++i) {
    const bool streamed_layer = expert_stream.enabled && i < static_cast<size_t>(g.num_hidden_layers);
    out.arena0_moe_layers.emplace_back(streamed_layer ? 0 : arena0_bytes[i]);
  }
  out.arena1_attn_head = Dsv41DeviceArena(arena1_bytes);
  out.arena2_small_embed = Dsv41DeviceArena(arena2_bytes);

  std::vector<Dsv41UploadOp> ops;
  ops.reserve(4096);

  {
    const std::string emb_name = stream_detail::PickExistingName(ck, "embed.weight", "model.embed_tokens.weight");
    const size_t emb_elems = static_cast<size_t>(g.vocab_size) * static_cast<size_t>(g.hidden_size);
    uint8_t* dst = out.arena2_small_embed.AllocBytes(emb_elems * sizeof(uint16_t));
    ops.push_back(MakeDsv41ToBf16Op(ck, emb_name, dst, emb_elems));
    out.embed_bf16 = reinterpret_cast<const uint16_t*>(dst);
  }
  out.norm_weight = gpu_weights_detail::PlanF32Upload(
      ck, stream_detail::PickExistingName(ck, "norm.weight", "model.norm.weight"), static_cast<size_t>(g.hidden_size),
      out.arena2_small_embed, ops);
  out.head = gpu_weights_detail::PlanLinearAltUpload(ck, "head", "lm_head", g.hidden_size, g.vocab_size,
                                                     out.arena1_attn_head, ops);

  out.layers.resize(static_cast<size_t>(g.num_hidden_layers));
  for (int layer_idx = 0; layer_idx < g.num_hidden_layers; ++layer_idx) {
    Dsv41DeviceLayerWeights& dl = out.layers[static_cast<size_t>(layer_idx)];
    dl.layer_id = layer_idx;
    dl.compress_ratio = out.cfg.CompressRatio(layer_idx);
    dl.is_kv_source = out.cfg.IsKvSource(layer_idx);
    dl.is_index_source = out.cfg.IsIndexSource(layer_idx);
    const int eslot = out.cfg.EngramSlotIndex(layer_idx);
    dl.has_engram = (eslot >= 0);

    const std::string lp = ck.Has("layers." + std::to_string(layer_idx) + ".attn_norm.weight")
                               ? ("layers." + std::to_string(layer_idx))
                               : ("model.layers." + std::to_string(layer_idx));
    const std::string ap = ck.Has(lp + ".attn.attn_sink") ? (lp + ".attn") : (lp + ".self_attn");
    const std::string fp =
        (ck.Has(lp + ".ffn.gate.weight") || ck.Has(lp + ".ffn.gate.trellis")) ? (lp + ".ffn") : (lp + ".mlp");

    dl.attn_norm = gpu_weights_detail::PlanF32Upload(ck, lp + ".attn_norm.weight", static_cast<size_t>(g.hidden_size),
                                                     out.arena2_small_embed, ops);
    dl.ffn_norm = gpu_weights_detail::PlanF32Upload(ck, lp + ".ffn_norm.weight", static_cast<size_t>(g.hidden_size),
                                                    out.arena2_small_embed, ops);
    const size_t hc_fn_elems = static_cast<size_t>(g.MixHcDim()) * static_cast<size_t>(g.HcFlatDim());
    dl.hc_attn_fn =
        gpu_weights_detail::PlanF32Upload(ck, lp + ".hc_attn_fn", hc_fn_elems, out.arena2_small_embed, ops);
    dl.hc_attn_base = gpu_weights_detail::PlanF32Upload(ck, lp + ".hc_attn_base", static_cast<size_t>(g.MixHcDim()),
                                                        out.arena2_small_embed, ops);
    dl.hc_attn_scale =
        gpu_weights_detail::PlanF32Upload(ck, lp + ".hc_attn_scale", 3u, out.arena2_small_embed, ops);
    dl.hc_ffn_fn = gpu_weights_detail::PlanF32Upload(ck, lp + ".hc_ffn_fn", hc_fn_elems, out.arena2_small_embed, ops);
    dl.hc_ffn_base = gpu_weights_detail::PlanF32Upload(ck, lp + ".hc_ffn_base", static_cast<size_t>(g.MixHcDim()),
                                                       out.arena2_small_embed, ops);
    dl.hc_ffn_scale =
        gpu_weights_detail::PlanF32Upload(ck, lp + ".hc_ffn_scale", 3u, out.arena2_small_embed, ops);

    dl.attn_sink = gpu_weights_detail::PlanF32Upload(ck, ap + ".attn_sink", static_cast<size_t>(g.num_attention_heads),
                                                     out.arena2_small_embed, ops);
    dl.wq_a = gpu_weights_detail::PlanLinearUpload(ck, ap + ".wq_a", g.hidden_size, g.q_lora_rank,
                                                   out.arena1_attn_head, ops);
    dl.q_norm = gpu_weights_detail::PlanF32Upload(ck, ap + ".q_norm.weight", static_cast<size_t>(g.q_lora_rank),
                                                  out.arena2_small_embed, ops);
    dl.wq_b = gpu_weights_detail::PlanLinearUpload(ck, ap + ".wq_b", g.q_lora_rank, g.num_attention_heads * g.head_dim,
                                                   out.arena1_attn_head, ops);
    dl.wkv = gpu_weights_detail::PlanLinearUpload(ck, ap + ".wkv", g.hidden_size, g.head_dim, out.arena1_attn_head, ops);
    dl.kv_norm = gpu_weights_detail::PlanF32Upload(ck, ap + ".kv_norm.weight", static_cast<size_t>(g.head_dim),
                                                   out.arena2_small_embed, ops);

    dl.wo_a_groups = gpu_weights_detail::PlanWoA(ck, ap + ".wo_a", g, out.arena1_attn_head, ops);
    dl.d_wo_a_groups = out.arena2_small_embed.UploadVector(dl.wo_a_groups);
    if (!dl.wo_a_groups.empty() && dl.wo_a_groups[0].IsExl3()) {
      int common_k = dl.wo_a_groups[0].exl3_k;
      for (const auto& sl : dl.wo_a_groups) {
        if (sl.exl3_k != common_k) {
          common_k = 0;
          break;
        }
      }
      dl.wo_a_exl3_k = common_k;
    }
    dl.wo_b = gpu_weights_detail::PlanLinearUpload(ck, ap + ".wo_b", g.OTotalRank(), g.hidden_size,
                                                   out.arena1_attn_head, ops);

    if (dl.is_kv_source) {
      dl.compressor.ratio = dl.compress_ratio;
      dl.compressor.wkv = gpu_weights_detail::PlanLinearUpload(ck, ap + ".compressor.wkv", g.hidden_size, g.head_dim,
                                                               out.arena1_attn_head, ops);
      if (dl.compress_ratio > 1) {
        dl.compressor.wgate = gpu_weights_detail::PlanLinearUpload(ck, ap + ".compressor.wgate", g.hidden_size,
                                                                   g.head_dim, out.arena1_attn_head, ops);
      }
      dl.compressor.norm_weight = gpu_weights_detail::PlanF32Upload(
          ck, ap + ".compressor.norm.weight", static_cast<size_t>(g.head_dim), out.arena2_small_embed, ops);
    }
    if (dl.is_index_source) {
      dl.indexer.owns_k = dl.is_kv_source;
      dl.indexer.wq_b = gpu_weights_detail::PlanLinearUpload(ck, ap + ".indexer.wq_b", g.q_lora_rank,
                                                             g.index_n_heads * g.index_head_dim, out.arena1_attn_head,
                                                             ops);
      dl.indexer.weights_proj = gpu_weights_detail::PlanLinearUpload(ck, ap + ".indexer.weights_proj", g.hidden_size,
                                                                     g.index_n_heads, out.arena1_attn_head, ops);
      if (dl.indexer.owns_k) {
        dl.indexer.wk = gpu_weights_detail::PlanLinearUpload(ck, ap + ".indexer.wk", g.head_dim, g.index_head_dim,
                                                             out.arena1_attn_head, ops);
        dl.indexer.k_norm = gpu_weights_detail::PlanF32Upload(
            ck, ap + ".indexer.k_norm.weight", static_cast<size_t>(g.index_head_dim), out.arena2_small_embed, ops);
      }
    }
    if (dl.has_engram) {
      dl.engram.layer_id = layer_idx;
      dl.engram.slot_idx = eslot;
      if (!out.engram_table.Layers()[eslot].fp8) {
        dl.engram.wkv = gpu_weights_detail::PlanLinearUpload(ck, lp + ".engram.wkv", g.EngramConcatDim(),
                                                             g.hidden_size * (g.hc_mult + 1), out.arena1_attn_head, ops);
        const size_t qk_elems = static_cast<size_t>(g.hc_mult) * static_cast<size_t>(g.hidden_size);
        dl.engram.q_weight =
            gpu_weights_detail::PlanF32Upload(ck, lp + ".engram.q_weight", qk_elems, out.arena2_small_embed, ops);
        dl.engram.k_weight =
            gpu_weights_detail::PlanF32Upload(ck, lp + ".engram.k_weight", qk_elems, out.arena2_small_embed, ops);
      }
    }

    dl.gate_proj = gpu_weights_detail::PlanLinearUpload(ck, fp + ".gate", g.hidden_size, g.n_routed_experts,
                                                        out.arena2_small_embed, ops);
    dl.gate_bias = gpu_weights_detail::PlanF32Upload(
        ck, stream_detail::PickExistingName(ck, fp + ".gate.bias", fp + ".gate.e_score_correction_bias"),
        static_cast<size_t>(g.n_routed_experts), out.arena2_small_embed, ops);
    if (ck.Has(fp + ".gate.bias_vl")) {
      dl.gate_bias_vl = gpu_weights_detail::PlanF32Upload(
          ck, fp + ".gate.bias_vl", static_cast<size_t>(g.n_routed_experts), out.arena2_small_embed, ops);
    }

    if (expert_stream.enabled) {
      out.expert_store->FillMetadata(layer_idx, dl.experts);
      dl.all_experts_exl3 = true;
      dl.all_experts_dense = false;
      dl.moe_widths = Dsv41MoeWidths::Detect(dl.experts);
      dl.d_experts = out.expert_store->DeviceTable(layer_idx);
    } else {
      const size_t expert_start = ops.size();
      dl.experts.resize(static_cast<size_t>(g.n_routed_experts));
      bool all_exl3 = true;
      bool all_dense = true;
      Dsv41DeviceArena& moe_arena = out.arena0_moe_layers[static_cast<size_t>(layer_idx)];
      for (int e = 0; e < g.n_routed_experts; ++e) {
        const std::string ep = fp + ".experts." + std::to_string(e);
        Dsv41DeviceExpert& ex = dl.experts[static_cast<size_t>(e)];
        ex.w1 = gpu_weights_detail::PlanLinearUpload(ck, ep + ".w1", g.hidden_size, g.moe_intermediate_size, moe_arena, ops);
        ex.w2 = gpu_weights_detail::PlanLinearUpload(ck, ep + ".w2", g.moe_intermediate_size, g.hidden_size, moe_arena, ops);
        ex.w3 = gpu_weights_detail::PlanLinearUpload(ck, ep + ".w3", g.hidden_size, g.moe_intermediate_size, moe_arena, ops);
        all_exl3 = all_exl3 && ex.w1.IsExl3() && ex.w2.IsExl3() && ex.w3.IsExl3();
        all_dense = all_dense && !ex.w1.IsExl3() && !ex.w2.IsExl3() && !ex.w3.IsExl3();
      }
      dl.all_experts_exl3 = all_exl3;
      dl.all_experts_dense = all_dense;
      dl.moe_widths = Dsv41MoeWidths::Detect(dl.experts);
      if (all_exl3) gpu_weights_detail::PlanExpertStripes(dl.experts, ops, expert_start, stream_cfg.stage_bytes);
      dl.d_experts = out.arena2_small_embed.UploadVector(dl.experts);
    }

    if (g.n_shared_experts > 0) {
      const int shared_inter = g.moe_intermediate_size * g.n_shared_experts;
      dl.shared_expert.w1 = gpu_weights_detail::PlanLinearUpload(ck, fp + ".shared_experts.w1", g.hidden_size,
                                                                 shared_inter, out.arena1_attn_head, ops);
      dl.shared_expert.w2 = gpu_weights_detail::PlanLinearUpload(ck, fp + ".shared_experts.w2", shared_inter,
                                                                 g.hidden_size, out.arena1_attn_head, ops);
      dl.shared_expert.w3 = gpu_weights_detail::PlanLinearUpload(ck, fp + ".shared_experts.w3", g.hidden_size,
                                                                 shared_inter, out.arena1_attn_head, ops);
    }
  }

  if (n_mtp > 0) {
    auto plan_mtp_uploads = [&](auto& mtp_ck) {
      if (g.dspark_block_size > 1 && (g.dspark_noise_token_id < 0 || g.dspark_noise_token_id >= g.vocab_size)) {
        throw std::invalid_argument("deepseek_v41 gpu_weights: dspark_noise_token_id out of vocab range");
      }
      const int n_taps = std::max<int>(1, static_cast<int>(out.cfg.dspark_target_layer_ids.size()));
      const int dspark_e = g.dspark_n_routed_experts > 0 ? g.dspark_n_routed_experts : g.n_routed_experts;
      const int dspark_k = g.dspark_num_experts_per_tok > 0 ? g.dspark_num_experts_per_tok : g.num_experts_per_tok;
      out.dspark.loaded = true;
      out.dspark.n_routed_experts = dspark_e;
      out.dspark.topk = dspark_k;
      out.dspark.main_proj = gpu_weights_detail::PlanLinearUpload(mtp_ck, "mtp.0.main_proj", n_taps * g.hidden_size,
                                                                  g.hidden_size, out.arena1_attn_head, ops);
      out.dspark.main_norm = gpu_weights_detail::PlanF32Upload(mtp_ck, "mtp.0.main_norm.weight",
                                                               static_cast<size_t>(g.hidden_size),
                                                               out.arena2_small_embed, ops);
      out.dspark.layers.resize(static_cast<size_t>(n_mtp));
      for (int m = 0; m < n_mtp; ++m) {
        Dsv41DeviceDsparkLayer& ml = out.dspark.layers[static_cast<size_t>(m)];
        ml.mtp_idx = m;
        const std::string mp = "mtp." + std::to_string(m);
        const std::string ap = mp + ".attn";
        const std::string fp = mp + ".ffn";
        ml.attn_norm = gpu_weights_detail::PlanF32Upload(mtp_ck, mp + ".attn_norm.weight",
                                                         static_cast<size_t>(g.hidden_size), out.arena2_small_embed,
                                                         ops);
        ml.ffn_norm = gpu_weights_detail::PlanF32Upload(mtp_ck, mp + ".ffn_norm.weight",
                                                        static_cast<size_t>(g.hidden_size), out.arena2_small_embed,
                                                        ops);
        const size_t hc_fn_elems = static_cast<size_t>(g.MixHcDim()) * static_cast<size_t>(g.HcFlatDim());
        ml.hc_attn_fn =
            gpu_weights_detail::PlanF32Upload(mtp_ck, mp + ".hc_attn_fn", hc_fn_elems, out.arena2_small_embed, ops);
        ml.hc_attn_base = gpu_weights_detail::PlanF32Upload(mtp_ck, mp + ".hc_attn_base",
                                                            static_cast<size_t>(g.MixHcDim()), out.arena2_small_embed,
                                                            ops);
        ml.hc_attn_scale =
            gpu_weights_detail::PlanF32Upload(mtp_ck, mp + ".hc_attn_scale", 3u, out.arena2_small_embed, ops);
        ml.hc_ffn_fn =
            gpu_weights_detail::PlanF32Upload(mtp_ck, mp + ".hc_ffn_fn", hc_fn_elems, out.arena2_small_embed, ops);
        ml.hc_ffn_base = gpu_weights_detail::PlanF32Upload(mtp_ck, mp + ".hc_ffn_base",
                                                           static_cast<size_t>(g.MixHcDim()), out.arena2_small_embed,
                                                           ops);
        ml.hc_ffn_scale =
            gpu_weights_detail::PlanF32Upload(mtp_ck, mp + ".hc_ffn_scale", 3u, out.arena2_small_embed, ops);
        ml.attn_sink = gpu_weights_detail::PlanF32Upload(mtp_ck, ap + ".attn_sink",
                                                         static_cast<size_t>(g.num_attention_heads),
                                                         out.arena2_small_embed, ops);
        ml.wq_a = gpu_weights_detail::PlanLinearUpload(mtp_ck, ap + ".wq_a", g.hidden_size, g.q_lora_rank,
                                                       out.arena1_attn_head, ops);
        ml.q_norm = gpu_weights_detail::PlanF32Upload(mtp_ck, ap + ".q_norm.weight", static_cast<size_t>(g.q_lora_rank),
                                                      out.arena2_small_embed, ops);
        ml.wq_b = gpu_weights_detail::PlanLinearUpload(mtp_ck, ap + ".wq_b", g.q_lora_rank,
                                                       g.num_attention_heads * g.head_dim, out.arena1_attn_head, ops);
        ml.wkv = gpu_weights_detail::PlanLinearUpload(mtp_ck, ap + ".wkv", g.hidden_size, g.head_dim,
                                                      out.arena1_attn_head, ops);
        ml.kv_norm = gpu_weights_detail::PlanF32Upload(mtp_ck, ap + ".kv_norm.weight", static_cast<size_t>(g.head_dim),
                                                       out.arena2_small_embed, ops);
        ml.wo_a_groups = gpu_weights_detail::PlanWoA(mtp_ck, ap + ".wo_a", g, out.arena1_attn_head, ops);
        ml.d_wo_a_groups = out.arena2_small_embed.UploadVector(ml.wo_a_groups);
        if (!ml.wo_a_groups.empty() && ml.wo_a_groups[0].IsExl3()) {
          int common_k = ml.wo_a_groups[0].exl3_k;
          for (const auto& sl : ml.wo_a_groups) {
            if (sl.exl3_k != common_k) {
              common_k = 0;
              break;
            }
          }
          ml.wo_a_exl3_k = common_k;
        }
        ml.wo_b = gpu_weights_detail::PlanLinearUpload(mtp_ck, ap + ".wo_b", g.OTotalRank(), g.hidden_size,
                                                       out.arena1_attn_head, ops);
        ml.gate_proj = gpu_weights_detail::PlanLinearUpload(mtp_ck, fp + ".gate", g.hidden_size, dspark_e,
                                                            out.arena2_small_embed, ops);
        ml.gate_bias = gpu_weights_detail::PlanF32Upload(
            mtp_ck, stream_detail::PickExistingName(mtp_ck, fp + ".gate.bias", fp + ".gate.e_score_correction_bias"),
            static_cast<size_t>(dspark_e), out.arena2_small_embed, ops);

        const size_t expert_start = ops.size();
        ml.experts.resize(static_cast<size_t>(dspark_e));
        bool all_exl3 = true, all_dense = true;
        Dsv41DeviceArena& moe_arena = out.arena0_moe_layers[static_cast<size_t>(g.num_hidden_layers + m)];
        for (int e = 0; e < dspark_e; ++e) {
          const std::string ep = fp + ".experts." + std::to_string(e);
          Dsv41DeviceExpert& ex = ml.experts[static_cast<size_t>(e)];
          ex.w1 = gpu_weights_detail::PlanLinearUpload(mtp_ck, ep + ".w1", g.hidden_size, g.moe_intermediate_size,
                                                       moe_arena, ops);
          ex.w2 = gpu_weights_detail::PlanLinearUpload(mtp_ck, ep + ".w2", g.moe_intermediate_size, g.hidden_size,
                                                       moe_arena, ops);
          ex.w3 = gpu_weights_detail::PlanLinearUpload(mtp_ck, ep + ".w3", g.hidden_size, g.moe_intermediate_size,
                                                       moe_arena, ops);
          all_exl3 = all_exl3 && ex.w1.IsExl3() && ex.w2.IsExl3() && ex.w3.IsExl3();
          all_dense = all_dense && !ex.w1.IsExl3() && !ex.w2.IsExl3() && !ex.w3.IsExl3();
        }
        ml.all_experts_exl3 = all_exl3;
        ml.all_experts_dense = all_dense;
        ml.moe_widths = Dsv41MoeWidths::Detect(ml.experts);
        if (all_exl3) gpu_weights_detail::PlanExpertStripes(ml.experts, ops, expert_start, stream_cfg.stage_bytes);
        ml.d_experts = out.arena2_small_embed.UploadVector(ml.experts);

        if (g.n_shared_experts > 0) {
          const int shared_inter = g.moe_intermediate_size * g.n_shared_experts;
          ml.shared_expert.w1 = gpu_weights_detail::PlanLinearUpload(mtp_ck, fp + ".shared_experts.w1", g.hidden_size,
                                                                     shared_inter, out.arena1_attn_head, ops);
          ml.shared_expert.w2 = gpu_weights_detail::PlanLinearUpload(mtp_ck, fp + ".shared_experts.w2", shared_inter,
                                                                     g.hidden_size, out.arena1_attn_head, ops);
          ml.shared_expert.w3 = gpu_weights_detail::PlanLinearUpload(mtp_ck, fp + ".shared_experts.w3", g.hidden_size,
                                                                     shared_inter, out.arena1_attn_head, ops);
        }
      }

      const std::string last = "mtp." + std::to_string(n_mtp - 1);
      out.dspark.final_norm = gpu_weights_detail::PlanF32Upload(
          mtp_ck, last + ".norm.weight", static_cast<size_t>(g.hidden_size), out.arena2_small_embed, ops);
      if (g.dspark_markov_rank > 0) {
        const std::string w1_name = stream_detail::PickExistingName(mtp_ck, last + ".markov_head.markov_w1.weight",
                                                                    last + ".markov_head.embed.weight");
        const size_t w1_elems = static_cast<size_t>(g.vocab_size) * static_cast<size_t>(g.dspark_markov_rank);
        if (mtp_ck.Info(w1_name).dtype == "BF16") {
          uint8_t* dst = out.arena2_small_embed.AllocBytes(w1_elems * sizeof(uint16_t));
          ops.push_back(MakeDsv41ToBf16Op(mtp_ck, w1_name, dst, w1_elems));
          out.dspark.markov_w1_bf16 = reinterpret_cast<const uint16_t*>(dst);
        } else {
          out.dspark.markov_w1_f32 =
              gpu_weights_detail::PlanF32Upload(mtp_ck, w1_name, w1_elems, out.arena2_small_embed, ops);
        }
        out.dspark.markov_w2 = gpu_weights_detail::PlanLinearAltUpload(
            mtp_ck, last + ".markov_head.markov_w2", last + ".markov_head.head", g.dspark_markov_rank, g.vocab_size,
            out.arena1_attn_head, ops);
      }
      if (mtp_ck.Has(last + ".confidence_head.proj.weight") || mtp_ck.Has(last + ".confidence_head.proj.trellis")) {
        out.dspark.confidence_proj = gpu_weights_detail::PlanLinearUpload(
            mtp_ck, last + ".confidence_head.proj", g.hidden_size + g.dspark_markov_rank, 1, out.arena1_attn_head, ops);
        out.dspark.has_confidence = true;
      }
    };
    if (overlay.Loaded()) plan_mtp_uploads(overlay);
    else plan_mtp_uploads(ck);
  }

  // Pass 3: execute bounded-staging stream plan (<= 64 MiB pinned host staging across workers, 1 open shard fd).
  const int eff_workers = std::max(1, stream_cfg.num_workers);
  const size_t eff_stage = Dsv41StageBytes(ops, stream_cfg);
  gpu_weights_detail::HipPinnedStages pinned(eff_workers, eff_stage);
  gpu_weights_detail::HipDeviceStreamSink sink(eff_workers);
  out.stream_stats = ExecuteDsv41StreamPlan(dir, ops, stream_cfg, sink, &pinned);
  if (overlay.Loaded()) overlay.VerifyUnmodified();

  // The 1214 shards mix SSD tables with projections. Reuse their pread descriptors
  // and the first upload stage, without mapping or uploading the embedding payload.
  for (const auto& layer : out.engram_table.Layers()) {
    const auto& p = layer.fp8;
    if (!p) continue;
    auto& eng = out.layers[layer.layer_id].engram;
    auto* wkv = out.arena1_attn_head.AllocBytes(p.rows * p.cols * sizeof(uint16_t));
    auto* q = out.arena2_small_embed.AllocBytes(p.norm_elems * sizeof(float));
    auto* k = out.arena2_small_embed.AllocBytes(p.norm_elems * sizeof(float));
    UploadDsv41EngramProjection(out.engram_table, eng.slot_idx, wkv, q, k, pinned.StageFor(0, eff_stage), eff_stage, sink);
    eng.wkv.in_dim = static_cast<int>(p.cols);
    eng.wkv.out_dim = static_cast<int>(p.rows);
    eng.wkv.exl3_k = -1;
    eng.wkv.weight_f16 = reinterpret_cast<const __half*>(wkv);
    eng.q_weight = reinterpret_cast<const float*>(q);
    eng.k_weight = reinterpret_cast<const float*>(k);
  }
  return out;
}

}  // namespace crucible::deepseekv41
