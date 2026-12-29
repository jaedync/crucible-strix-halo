// 3-arena HIP device weight allocator and checkpoint loader for GLM-5.3-Flash (glm5_next).
// Streams validated safetensors (EXL3 mul1 K=2..8 + K2.5/K3.5 routed experts, or dense BF16/F16/F32)
// into contiguous 256B-aligned arenas to avoid KFD vm.max_map_count pressure on 128 GB UMA.
#pragma once

#include "../../exl3/decode_support.h"
#include "../../exl3/kernels/lane_window.h"
#include "../../exl3/safetensors.h"
#include "../../gfx1151/common.h"
#include "../../runtime/fatal.h"
#include "arena_plan.h"
#include "config.h"
#include "gpu_state.h"
#include "pack_reader.h"
#include "stream_loader.h"
#include "tensors.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace crucible::glm5next {

struct Glm5NextDeviceArena {
  uint8_t* base = nullptr;
  size_t capacity = 0;
  size_t offset = 0;

  Glm5NextDeviceArena() = default;
  explicit Glm5NextDeviceArena(size_t bytes) : capacity(Align256(bytes)), offset(0) {
    if (capacity > 0) HIP_OK(hipMalloc(&base, capacity));
  }
  ~Glm5NextDeviceArena() { Release(); }

  Glm5NextDeviceArena(const Glm5NextDeviceArena&) = delete;
  Glm5NextDeviceArena& operator=(const Glm5NextDeviceArena&) = delete;
  Glm5NextDeviceArena(Glm5NextDeviceArena&& o) noexcept : base(o.base), capacity(o.capacity), offset(o.offset) {
    o.base = nullptr;
    o.capacity = 0;
    o.offset = 0;
  }
  Glm5NextDeviceArena& operator=(Glm5NextDeviceArena&& o) noexcept {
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
    const size_t aligned = Align256(n);
    if (aligned > capacity - offset) {
      throw std::runtime_error("glm5_next: DeviceArena capacity exceeded");
    }
    uint8_t* p = base + offset;
    offset += aligned;
    return p;
  }

  template <class T>
  T* UploadVector(const std::vector<T>& host) {
    if (host.empty()) return nullptr;
    const size_t bytes = CheckedMulBytes(host.size(), sizeof(T));
    uint8_t* dst = AllocBytes(bytes);
    HIP_OK(hipMemcpy(dst, host.data(), bytes, hipMemcpyHostToDevice));
    return reinterpret_cast<T*>(dst);
  }

  uint8_t* UploadRaw(const void* src, size_t bytes) {
    if (bytes == 0) return nullptr;
    if (!src) throw std::invalid_argument("glm5_next: null source pointer in UploadRaw");
    uint8_t* dst = AllocBytes(bytes);
    HIP_OK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
    return dst;
  }
};

struct Glm5NextDeviceMhcWeights {
  const float* base = nullptr;    // [2*m + m*m]
  const __half* fn_f16 = nullptr; // [2*m + m*m, m*H] F16 (2x less mHC bandwidth + 70 MiB RAM saved)
  const float* scale = nullptr;   // [3]
};

struct Glm5NextDeviceKdaWeights {
  Glm5NextLinearRef qkv_proj;   // H -> 3 * kw
  Glm5NextLinearRef o_proj;     // kw -> H
  const float* o_norm = nullptr;
  bool o_norm_per_head = true;
  const __half* f_a_w_f16 = nullptr;  // [f_rank, H] F16
  const __half* f_b_w_f16 = nullptr;  // [kw, f_rank] F16
  int f_rank = 0;
  const __half* g_a_w_f16 = nullptr;  // [g_rank, H] F16
  const __half* g_b_w_f16 = nullptr;  // [kw, g_rank] F16
  int g_rank = 0;
  const float* a_log = nullptr;       // [kda_num_heads]
  const __half* b_proj_f16 = nullptr; // [kda_num_heads, H] F16
  const float* conv1d = nullptr;      // [3 * kw, kernel_size]
  const float* dt_bias = nullptr;     // [kw] or [kda_num_heads]
  bool dt_bias_per_head = false;
};

struct Glm5NextDeviceMlaWeights {
  Glm5NextLinearRef q_a_proj;            // H -> q_lora_rank
  const float* q_a_norm = nullptr;       // [q_lora_rank]
  Glm5NextLinearRef q_b_proj;            // q_lora_rank -> num_heads * qk_dim
  Glm5NextLinearRef kv_a_proj;           // H -> kv_lora_rank
  const float* kv_a_norm = nullptr;      // [kv_lora_rank]
  const __half* w_uk_f16 = nullptr;      // [num_heads, qk_nope_head_dim, kv_lora_rank] F16 (native sc_2.60bpw!)
  const __half* w_uv_f16 = nullptr;      // [num_heads, v_head_dim, kv_lora_rank] F16
  Glm5NextLinearRef o_proj;              // num_heads * v_dim -> H
  // DSA pooled Lightning Indexer.
  Glm5NextLinearRef idx_wq_b;            // q_lora_rank -> index_n_heads * index_head_dim
  const __half* idx_wk_f16 = nullptr;         // [index_head_dim, H] F16
  const float* idx_k_norm_w = nullptr;        // [index_head_dim]
  const float* idx_k_norm_b = nullptr;        // [index_head_dim]
  const __half* idx_weights_proj_f16 = nullptr;  // [index_n_heads, H] F16
  const float* idx_compress_ape = nullptr;       // [index_kpool, index_head_dim]
  const __half* idx_compress_gate_f16 = nullptr; // [index_head_dim, H] F16
};

struct Glm5NextDeviceMoeWeights {
  const __half* router_w_f16 = nullptr;    // [n_routed_experts, H] F16
  const float* correction_bias = nullptr;  // [n_routed_experts]
  bool has_shared = false;
  bool all_experts_exl3 = false;
  bool has_half_experts = false;
  bool all_k25 = false;
  bool has_int_experts = false;
  Glm5NextDeviceExpert shared;
  std::vector<Glm5NextDeviceExpert> experts;
  const Glm5NextDeviceExpert* d_experts = nullptr;  // device-resident table [n_routed_experts] for zero-sync routing
};

struct Glm5NextDeviceLayerWeights {
  LayerKind attn_kind = LayerKind::kLinearKda;
  MlpKind mlp_kind = MlpKind::kDense;
  Glm5NextDeviceMhcWeights hc_attn;
  Glm5NextDeviceMhcWeights hc_ffn;
  const float* input_norm = nullptr;
  const float* post_attn_norm = nullptr;
  Glm5NextDeviceKdaWeights kda;
  Glm5NextDeviceMlaWeights mla;
  Glm5NextDeviceExpert dense_mlp;
  Glm5NextDeviceMoeWeights moe;
};

struct Glm5NextDeviceMtpWeights {
  const float* enorm = nullptr;
  const float* hnorm = nullptr;
  Glm5NextLinearRef eh_proj;          // 2*H -> H
  const float* shared_head_norm = nullptr;
  const float* input_norm = nullptr;
  const float* post_attn_norm = nullptr;
  Glm5NextDeviceMlaWeights mla;
  Glm5NextDeviceMoeWeights moe;
};

struct Glm5NextDeviceVisionBlock {
  const float* norm1 = nullptr;
  const float* norm2 = nullptr;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
  bool q_norm_per_head = true;
  bool k_norm_per_head = true;
  bool split_qkv = false;
  Glm5NextLinearRef q_proj, k_proj, v_proj;  // split EXL3 (or dense)
  Glm5NextLinearRef qkv_fused;               // unquantized fallback [3*H, H]
  Glm5NextLinearRef proj;
  Glm5NextLinearRef mlp_gate, mlp_up, mlp_down;
};

struct Glm5NextDeviceVisionWeights {
  bool loaded = false;
  const float* patch_embed_w = nullptr;
  const float* patch_embed_b = nullptr;
  std::vector<Glm5NextDeviceVisionBlock> blocks;
  const float* post_layernorm = nullptr;
  const float* downsample_w = nullptr;
  const float* downsample_b = nullptr;
  int downsample_out_dim = 0;
  Glm5NextLinearRef merger_proj;
  const float* merger_post_norm_w = nullptr;
  const float* merger_post_norm_b = nullptr;
  Glm5NextLinearRef merger_gate, merger_up, merger_down;
};

struct Glm5NextDeviceWeights {
  Glm5NextConfig cfg;
  PackFormat format = PackFormat::kDenseBf16;
  int max_kda_rank = 128;

  // 3-arena storage:
  //   arena0_moe_layers: one contiguous allocation per sparse MoE layer (trunk + MTP)
  //   arena1_attn_head_vision: all EXL3/dense attention, dense MLP, lm_head, MTP eh_proj, and vision linears
  //   arena2_small_embed: embed_tokens, final norm, mHC, norms, router gates, KDA/MLA unquantized weights
  std::vector<Glm5NextDeviceArena> arena0_moe_layers;
  Glm5NextDeviceArena arena1_attn_head_vision;
  Glm5NextDeviceArena arena2_small_embed;

  const uint16_t* embed_tokens_bf16 = nullptr;  // [vocab_size, hidden_size] BF16 (saves 1.27 GiB on 154880 x 4096)
  const float* final_norm = nullptr;            // [hidden_size]
  Glm5NextLinearRef lm_head;                    // hidden_size -> vocab_size

  // Read-only Q2 head shared by the draft and target. Selection buffers belong to each session.
  Glm5NextDeviceArena arena_draft_q2;
  uint4* draft_head_q2_words = nullptr;    // [vocab_size * 64] uint4
  __half* draft_head_q2_scales = nullptr;  // [vocab_size * 64] half
  Glm5NextHeadMode head_mode = Glm5NextHeadMode::kOff;
  bool FrontQ2() const noexcept { return head_mode != Glm5NextHeadMode::kOff; }
  int draft_head_q2_vocab = 0;

  std::vector<Glm5NextDeviceLayerWeights> layers;
  std::vector<Glm5NextDeviceMtpWeights> mtp_layers;
  Glm5NextDeviceVisionWeights vision;

  size_t AllocationCount() const noexcept {
    return arena0_moe_layers.size() + (arena1_attn_head_vision.base ? 1u : 0u) +
           (arena2_small_embed.base ? 1u : 0u);
  }
};

namespace detail {

inline size_t LinearUploadBytes(st::Checkpoint& ck, const std::string& prefix, int in_dim, int out_dim, bool exl3,
                                bool allow_half_width, bool check_bias) {
  size_t total = 0;
  if (exl3 && ck.Has(prefix + ".trellis")) {
    const int k = RequireUploadTrellis(ck, prefix, in_dim, out_dim, allow_half_width);
    const size_t n_tiles = CheckedMulBytes(static_cast<size_t>(in_dim / 16), static_cast<size_t>(out_dim / 16));
    const size_t tile_bytes = CheckedMulBytes(static_cast<size_t>(crucible::TileDwords(k)), sizeof(uint32_t));
    total = CheckedAddBytes(total, Align256(CheckedMulBytes(n_tiles, tile_bytes)));
    total = CheckedAddBytes(total, Align256(CheckedMulBytes(static_cast<size_t>(in_dim), sizeof(uint16_t))));
    total = CheckedAddBytes(total, Align256(CheckedMulBytes(static_cast<size_t>(out_dim), sizeof(uint16_t))));
  } else {
    const st::TensorInfo wi = RequireUploadWeight(ck, prefix, in_dim, out_dim);
    const size_t elem_b = (wi.dtype == "F16") ? sizeof(uint16_t) : sizeof(float);
    total = CheckedAddBytes(total, Align256(CheckedMul3(static_cast<size_t>(out_dim), static_cast<size_t>(in_dim),
                                                        elem_b)));
  }
  if (check_bias && ck.Has(prefix + ".bias")) {
    total = CheckedAddBytes(total, Align256(CheckedMulBytes(static_cast<size_t>(out_dim), sizeof(float))));
  }
  return total;
}

inline size_t TensorF32Bytes(st::Checkpoint& ck, const std::string& name) {
  const st::TensorInfo ti = ck.Info(name);
  return Align256(CheckedMulBytes(TensorElemCount(ti, name), sizeof(float)));
}

inline size_t TensorBf16Bytes(st::Checkpoint& ck, const std::string& name) {
  const st::TensorInfo ti = ck.Info(name);
  return Align256(CheckedMulBytes(TensorElemCount(ti, name), sizeof(uint16_t)));
}

inline size_t TensorF16Bytes(st::Checkpoint& ck, const std::string& name) {
  const st::TensorInfo ti = ck.Info(name);
  return Align256(CheckedMulBytes(TensorElemCount(ti, name), sizeof(uint16_t)));
}

// Plan-mode upload helpers: assign exact arena offsets and emit Glm5NextUploadOp entries without reading disk.
inline const __half* PlanTensorF16(st::Checkpoint& ck, Glm5NextDeviceArena& arena, const std::string& name,
                                   std::vector<Glm5NextUploadOp>& ops) {
  const st::TensorInfo ti = ck.Info(name);
  const size_t elems = TensorElemCount(ti, name);
  uint8_t* dst = arena.AllocBytes(CheckedMulBytes(elems, sizeof(uint16_t)));
  ops.push_back(MakeToF16Op(ck, name, dst, elems));
  return reinterpret_cast<const __half*>(dst);
}

inline const uint16_t* PlanTensorBf16(st::Checkpoint& ck, Glm5NextDeviceArena& arena, const std::string& name,
                                      std::vector<Glm5NextUploadOp>& ops) {
  const st::TensorInfo ti = ck.Info(name);
  const size_t elems = TensorElemCount(ti, name);
  uint8_t* dst = arena.AllocBytes(CheckedMulBytes(elems, sizeof(uint16_t)));
  ops.push_back(MakeToBf16Op(ck, name, dst, elems));
  return reinterpret_cast<const uint16_t*>(dst);
}

inline const float* PlanTensorF32(st::Checkpoint& ck, Glm5NextDeviceArena& arena, const std::string& name,
                                  std::vector<Glm5NextUploadOp>& ops) {
  const st::TensorInfo ti = ck.Info(name);
  const size_t elems = TensorElemCount(ti, name);
  uint8_t* dst = arena.AllocBytes(CheckedMulBytes(elems, sizeof(float)));
  ops.push_back(MakeToF32Op(ck, name, dst, elems));
  return reinterpret_cast<const float*>(dst);
}

inline Glm5NextLinearRef PlanLinear(st::Checkpoint& ck, Glm5NextDeviceArena& arena, const std::string& prefix,
                                    int in_dim, int out_dim, bool exl3, bool allow_half_width, bool check_bias,
                                    std::vector<Glm5NextUploadOp>& ops) {
  Glm5NextLinearRef ref;
  ref.in_dim = in_dim;
  ref.out_dim = out_dim;
  if (exl3 && ck.Has(prefix + ".trellis")) {
    const int k = RequireUploadTrellis(ck, prefix, in_dim, out_dim, allow_half_width);
    ref.k = k;
    const size_t n_tiles = CheckedMulBytes(static_cast<size_t>(in_dim / 16), static_cast<size_t>(out_dim / 16));
    const size_t t_bytes = CheckedMulBytes(static_cast<size_t>(crucible::TileDwords(k)), sizeof(uint32_t));
    const size_t bytes = CheckedMulBytes(n_tiles, t_bytes);
    uint8_t* dst_tiles = arena.AllocBytes(bytes);
    ops.push_back(MakeExl3TrellisOp(ck, prefix + ".trellis", dst_tiles, in_dim, out_dim, k));
    ref.tiles = reinterpret_cast<const uint32_t*>(dst_tiles);

    const size_t suh_bytes = CheckedMulBytes(static_cast<size_t>(in_dim), sizeof(uint16_t));
    uint8_t* dst_suh = arena.AllocBytes(suh_bytes);
    ops.push_back(MakeRawDirectOp(ck, prefix + ".suh", dst_suh, suh_bytes));
    ref.suh = reinterpret_cast<const __half*>(dst_suh);

    const size_t svh_bytes = CheckedMulBytes(static_cast<size_t>(out_dim), sizeof(uint16_t));
    uint8_t* dst_svh = arena.AllocBytes(svh_bytes);
    ops.push_back(MakeRawDirectOp(ck, prefix + ".svh", dst_svh, svh_bytes));
    ref.svh = reinterpret_cast<const __half*>(dst_svh);
  } else {
    ref.k = 0;
    const st::TensorInfo wi = RequireUploadWeight(ck, prefix, in_dim, out_dim);
    if (wi.dtype == "F16") {
      // Native F16 on disk (for example tekosML 91GB indexer.wq_b): upload losslessly as FP16 (2x smaller + WMMA).
      ref.dense_w_f16 = PlanTensorF16(ck, arena, prefix + ".weight", ops);
    } else {
      ref.dense_w = PlanTensorF32(ck, arena, prefix + ".weight", ops);
    }
  }
  if (check_bias && ck.Has(prefix + ".bias")) {
    ref.bias = PlanTensorF32(ck, arena, prefix + ".bias", ops);
  }
  return ref;
}

inline void PlanSplitKvF16(st::Checkpoint& ck, Glm5NextDeviceArena& arena, const std::string& name,
                           const Glm5NextGeometry& g, const __half*& out_w_uk, const __half*& out_w_uv,
                           std::vector<Glm5NextUploadOp>& ops) {
  const int H = g.num_attention_heads;
  const int Dk = g.qk_nope_head_dim;
  const int Dv = g.v_head_dim;
  const int R = g.kv_lora_rank;
  const size_t uk_bytes = CheckedMul4(static_cast<size_t>(H), static_cast<size_t>(Dk), static_cast<size_t>(R), sizeof(uint16_t));
  const size_t uv_bytes = CheckedMul4(static_cast<size_t>(H), static_cast<size_t>(Dv), static_cast<size_t>(R), sizeof(uint16_t));
  uint8_t* dst_uk = arena.AllocBytes(uk_bytes);
  uint8_t* dst_uv = arena.AllocBytes(uv_bytes);
  ops.push_back(MakeSplitKvF16Op(ck, name, dst_uk, dst_uv, H, Dk, Dv, R));
  out_w_uk = reinterpret_cast<const __half*>(dst_uk);
  out_w_uv = reinterpret_cast<const __half*>(dst_uv);
}

// Fail-soft reusable pinned staging buffers + non-blocking HIP streams for ExecuteGlm5NextStreamPlan.
struct HipPinnedStages {
  struct Slot {
    uint8_t* pinned = nullptr;
    size_t pinned_cap = 0;
    std::vector<uint8_t> fallback;
  };
  std::vector<Slot> slots;
  const crucible::FatalMode fatal_mode = crucible::CurrentFatalMode();  // upload workers call StageFor

  HipPinnedStages(int workers, size_t initial_bytes) : slots(static_cast<size_t>(workers)) {
    try {
      for (auto& s : slots) {
        if (hipHostMalloc(reinterpret_cast<void**>(&s.pinned), initial_bytes) == hipSuccess) {
          s.pinned_cap = initial_bytes;
        } else {
          (void)hipGetLastError();
          s.pinned = nullptr;
          s.pinned_cap = 0;
          s.fallback.resize(initial_bytes);
        }
      }
    } catch (...) {
      for (auto& s : slots) {
        if (s.pinned) {
          HIP_OK_CLEANUP(hipHostFree(s.pinned));
          s.pinned = nullptr;
          s.pinned_cap = 0;
        }
      }
      throw;
    }
  }
  ~HipPinnedStages() {
    for (auto& s : slots) {
      if (s.pinned) HIP_OK_CLEANUP(hipHostFree(s.pinned));
    }
  }
  HipPinnedStages(const HipPinnedStages&) = delete;
  HipPinnedStages& operator=(const HipPinnedStages&) = delete;

  uint8_t* StageFor(int worker, size_t need_bytes) {
    const crucible::FatalScope fatal_scope(fatal_mode);
    auto& s = slots[static_cast<size_t>(worker)];
    if (s.pinned && need_bytes <= s.pinned_cap) return s.pinned;
    if (s.pinned) {
      void* next = nullptr;
      if (hipHostMalloc(&next, need_bytes) == hipSuccess) {
        uint8_t* const old = std::exchange(s.pinned, static_cast<uint8_t*>(next));  // owned before a throw
        s.pinned_cap = need_bytes;
        HIP_OK(hipHostFree(old));
        return s.pinned;
      }
      (void)hipGetLastError();
    }
    if (s.fallback.size() < need_bytes) s.fallback.resize(need_bytes);
    return s.fallback.data();
  }
};

struct HipDeviceStreamSink {
  std::vector<hipStream_t> streams;
  const crucible::FatalMode fatal_mode = crucible::CurrentFatalMode();  // upload workers call Copy1D and Copy2D

  explicit HipDeviceStreamSink(int workers) : streams(static_cast<size_t>(workers), nullptr) {
    try {
      for (auto& st : streams) HIP_OK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    } catch (...) {
      for (auto& st : streams) {
        if (st) {
          HIP_OK_CLEANUP(hipStreamDestroy(st));
          st = nullptr;
        }
      }
      throw;
    }
  }
  ~HipDeviceStreamSink() {
    for (auto& st : streams) {
      if (st) HIP_OK_CLEANUP(hipStreamDestroy(st));
    }
  }
  HipDeviceStreamSink(const HipDeviceStreamSink&) = delete;
  HipDeviceStreamSink& operator=(const HipDeviceStreamSink&) = delete;

  void Copy1D(uint8_t* dst, const uint8_t* src, size_t bytes, int worker) {
    const crucible::FatalScope fatal_scope(fatal_mode);
    hipStream_t st = streams[static_cast<size_t>(worker)];
    HIP_OK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, st));
    HIP_OK(hipStreamSynchronize(st));
  }

  void Copy2D(uint8_t* dst, size_t dpitch, const uint8_t* src, size_t spitch, size_t width, size_t height, int worker) {
    const crucible::FatalScope fatal_scope(fatal_mode);
    hipStream_t st = streams[static_cast<size_t>(worker)];
    HIP_OK(hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, hipMemcpyHostToDevice, st));
    HIP_OK(hipStreamSynchronize(st));
  }
};

}  // namespace detail

// Validates checkpoint on disk via ValidateGlm5NextPack and uploads all text, MTP, and vision weights into 3 GPU arenas.
inline Glm5NextDeviceWeights LoadGlm5NextGpuWeightsFromCheckpoint(const std::string& dir, const Glm5NextConfig& cfg) {
  const auto& g = cfg.geom;
  // Fail closed on any geometry exceeding compile-time gfx1151 kernel LDS limits (M4).
  if (g.kv_lora_rank > 512) throw std::invalid_argument("glm5_next gpu: kv_lora_rank exceeds kernel limit 512");
  if (g.qk_nope_head_dim > 256 || g.v_head_dim > 256) {
    throw std::invalid_argument("glm5_next gpu: MLA head_dim exceeds kernel limit 256");
  }
  if (g.index_kpool > 16) throw std::invalid_argument("glm5_next gpu: index_kpool exceeds kernel limit 16");
  if (g.index_head_dim > 256) throw std::invalid_argument("glm5_next gpu: index_head_dim exceeds kernel limit 256");
  if ((g.index_topk + g.index_kpool - 1) / g.index_kpool > 512) {
    throw std::invalid_argument("glm5_next gpu: ceil(index_topk/index_kpool) exceeds kernel limit 512");
  }
  if (g.kda_head_dim > 256) throw std::invalid_argument("glm5_next gpu: kda_head_dim exceeds kernel limit 256");
  if (g.n_routed_experts > 512) throw std::invalid_argument("glm5_next gpu: n_routed_experts exceeds kernel limit 512");
  if (g.n_group > 32) throw std::invalid_argument("glm5_next gpu: n_group exceeds kernel limit 32");
  if (static_cast<size_t>(g.hidden_size) * sizeof(uint16_t) > 65536u ||
      static_cast<size_t>(g.moe_intermediate_size) * sizeof(uint16_t) > 65536u) {
    throw std::invalid_argument("glm5_next gpu: hidden_size or moe_intermediate_size exceeds 64 KiB MoE GEMV LDS");
  }
  if (cfg.has_vision && cfg.vision.HeadDim() > 128) {
    throw std::invalid_argument("glm5_next gpu: vision head_dim exceeds kernel limit 128");
  }

  const auto t_start = std::chrono::steady_clock::now();
  st::Checkpoint ck(dir);
  const Glm5NextShardIdentityMap shards = CaptureGlm5NextShards(ck);
  const Glm5NextPackSummary sum = ValidateGlm5NextPack(ck, cfg);
  const bool exl3 = (sum.format == PackFormat::kExl3Mul1);

  Glm5NextDeviceWeights dw;
  dw.cfg = cfg;
  dw.format = sum.format;

  // Pass 1: exact byte sizing for Arena 0 (per MoE layer), Arena 1 (attention/head/dense/vision linears),
  //         and Arena 2 (BF16 embed_tokens, norms, mHC, KDA/MLA unquantized weights).
  size_t a1_bytes = 0;
  size_t a2_bytes = 0;
  std::vector<size_t> moe_arena_bytes;

  a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorBf16Bytes(ck, "model.language_model.embed_tokens.weight"));
  a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, "model.language_model.norm.weight"));
  if (g.tie_word_embeddings) {
    a1_bytes = CheckedAddBytes(a1_bytes, detail::TensorF32Bytes(ck, "model.language_model.embed_tokens.weight"));
  } else {
    a1_bytes = CheckedAddBytes(a1_bytes,
                               detail::LinearUploadBytes(ck, "lm_head", g.hidden_size, g.vocab_size, exl3, false, false));
  }

  auto size_mla = [&](const std::string& lp) {
    const std::string ap = lp + "self_attn.";
    a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, ap + "q_a_proj", g.hidden_size, g.q_lora_rank, exl3, false, false));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, ap + "q_a_layernorm.weight"));
    a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, ap + "q_b_proj", g.q_lora_rank, g.MlaQWidth(), exl3, false, false));
    a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, ap + "kv_a_proj_with_mqa", g.hidden_size, g.kv_lora_rank, exl3, false, false));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, ap + "kv_a_layernorm.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, Align256(CheckedMul4(static_cast<size_t>(g.num_attention_heads), static_cast<size_t>(g.qk_nope_head_dim), static_cast<size_t>(g.kv_lora_rank), sizeof(uint16_t))));
    a2_bytes = CheckedAddBytes(a2_bytes, Align256(CheckedMul4(static_cast<size_t>(g.num_attention_heads), static_cast<size_t>(g.v_head_dim), static_cast<size_t>(g.kv_lora_rank), sizeof(uint16_t))));
    a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, ap + "o_proj", g.MlaVWidth(), g.hidden_size, exl3, false, false));
    a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, ap + "indexer.wq_b", g.q_lora_rank, g.IndexerQWidth(), exl3, false, false));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF16Bytes(ck, ap + "indexer.wk.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, ap + "indexer.k_norm.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, ap + "indexer.k_norm.bias"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF16Bytes(ck, ap + "indexer.weights_proj.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, ap + "indexer.index_kpool_compress_ape"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF16Bytes(ck, ap + "indexer.index_kpool_compress_gate"));
  };

  auto size_moe = [&](const std::string& lp) -> size_t {
    const std::string mp = lp + "mlp.";
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF16Bytes(ck, mp + "gate.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, mp + "gate.e_score_correction_bias"));
    a2_bytes = CheckedAddBytes(
        a2_bytes, Align256(CheckedMulBytes(static_cast<size_t>(g.n_routed_experts), sizeof(Glm5NextDeviceExpert))));
    size_t mb = 0;
    if (g.n_shared_experts > 0) {
      const int sw = g.n_shared_experts * g.moe_intermediate_size;
      mb = CheckedAddBytes(mb, detail::LinearUploadBytes(ck, mp + "shared_experts.gate_proj", g.hidden_size, sw, exl3, false, false));
      mb = CheckedAddBytes(mb, detail::LinearUploadBytes(ck, mp + "shared_experts.up_proj", g.hidden_size, sw, exl3, false, false));
      mb = CheckedAddBytes(mb, detail::LinearUploadBytes(ck, mp + "shared_experts.down_proj", sw, g.hidden_size, exl3, false, false));
    }
    for (int e = 0; e < g.n_routed_experts; ++e) {
      const std::string ep = mp + "experts." + std::to_string(e) + ".";
      mb = CheckedAddBytes(mb, detail::LinearUploadBytes(ck, ep + "gate_proj", g.hidden_size, g.moe_intermediate_size, exl3, true, false));
      mb = CheckedAddBytes(mb, detail::LinearUploadBytes(ck, ep + "up_proj", g.hidden_size, g.moe_intermediate_size, exl3, true, false));
      mb = CheckedAddBytes(mb, detail::LinearUploadBytes(ck, ep + "down_proj", g.moe_intermediate_size, g.hidden_size, exl3, true, false));
    }
    return mb;
  };

  for (int l = 0; l < g.num_hidden_layers; ++l) {
    const std::string lp = LayerPrefix(l);
    if (g.mhc) {
      for (const char* tag : {"hc_attn_", "hc_ffn_"}) {
        a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, lp + tag + "base"));
        a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF16Bytes(ck, lp + tag + "fn"));
        a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, lp + tag + "scale"));
      }
    }
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, lp + "input_layernorm.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, lp + "post_attention_layernorm.weight"));

    if (cfg.layer_types[static_cast<size_t>(l)] == LayerKind::kLinearKda) {
      const std::string ap = lp + "self_attn.";
      const int kw = g.KdaProjWidth();
      a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, ap + "qkv_proj", g.hidden_size, 3 * kw, exl3, false, false));
      a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, ap + "o_proj", kw, g.hidden_size, exl3, false, false));
      for (const char* t : {"o_norm.weight", "A_log", "conv1d.weight", "dt_bias"}) {
        a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, ap + t));
      }
      for (const char* t : {"f_a_proj.weight", "f_b_proj.weight", "g_a_proj.weight", "g_b_proj.weight", "b_proj.weight"}) {
        a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF16Bytes(ck, ap + t));
      }
      const int fr = static_cast<int>(ck.Info(ap + "f_a_proj.weight").shape[0]);
      const int gr = static_cast<int>(ck.Info(ap + "g_a_proj.weight").shape[0]);
      dw.max_kda_rank = std::max({dw.max_kda_rank, fr, gr});
    } else {
      size_mla(lp);
    }

    if (cfg.mlp_layer_types[static_cast<size_t>(l)] == MlpKind::kDense) {
      a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, lp + "mlp.gate_proj", g.hidden_size, g.intermediate_size, exl3, false, false));
      a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, lp + "mlp.up_proj", g.hidden_size, g.intermediate_size, exl3, false, false));
      a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, lp + "mlp.down_proj", g.intermediate_size, g.hidden_size, exl3, false, false));
    } else {
      moe_arena_bytes.push_back(size_moe(lp));
    }
  }

  for (int m = 0; m < g.num_nextn_predict_layers; ++m) {
    const std::string lp = LayerPrefix(g.num_hidden_layers + m);
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, lp + "enorm.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, lp + "hnorm.weight"));
    a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, lp + "eh_proj", 2 * g.hidden_size, g.hidden_size, exl3, false, false));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, lp + "shared_head.norm.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, lp + "input_layernorm.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, lp + "post_attention_layernorm.weight"));
    size_mla(lp);
    moe_arena_bytes.push_back(size_moe(lp));
  }

  if (cfg.has_vision) {
    const auto& v = cfg.vision;
    const int64_t qkv_rows64 = detail::CheckedMulInt64(3, v.hidden_size, "3*vision.hidden_size");
    if (qkv_rows64 <= 0 || qkv_rows64 > std::numeric_limits<int>::max() || v.hidden_size > kVisionMaxHiddenSize) {
      throw std::invalid_argument("glm5_next gpu: vision qkv width exceeds limits");
    }
    const int qkv_rows = static_cast<int>(qkv_rows64);
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, "model.visual.patch_embed.proj.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, "model.visual.patch_embed.proj.bias"));
    for (int b = 0; b < v.depth; ++b) {
      const std::string bp = VisionBlockPrefix(b);
      a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, bp + "norm1.weight"));
      a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, bp + "norm2.weight"));
      a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, bp + "attn.q_norm.weight"));
      a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, bp + "attn.k_norm.weight"));
      if (exl3 && ck.Has(bp + "attn.q_proj.trellis")) {
        a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, bp + "attn.q_proj", v.hidden_size, v.hidden_size, true, false, v.attention_bias));
        a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, bp + "attn.k_proj", v.hidden_size, v.hidden_size, true, false, v.attention_bias));
        a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, bp + "attn.v_proj", v.hidden_size, v.hidden_size, true, false, v.attention_bias));
      } else {
        a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, bp + "attn.qkv", v.hidden_size, qkv_rows, false, false, v.attention_bias));
      }
      a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, bp + "attn.proj", v.hidden_size, v.hidden_size, exl3, false, v.attention_bias));
      a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, bp + "mlp.gate_proj", v.hidden_size, v.intermediate_size, exl3, false, v.attention_bias));
      a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, bp + "mlp.up_proj", v.hidden_size, v.intermediate_size, exl3, false, v.attention_bias));
      a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, bp + "mlp.down_proj", v.intermediate_size, v.hidden_size, exl3, false, v.attention_bias));
    }
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, "model.visual.post_layernorm.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, "model.visual.downsample.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, "model.visual.downsample.bias"));
    const int ds_out = static_cast<int>(ck.Info("model.visual.downsample.weight").shape[0]);
    a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, "model.visual.merger.proj", ds_out, v.out_hidden_size, exl3, false, true));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, "model.visual.merger.post_projection_norm.weight"));
    a2_bytes = CheckedAddBytes(a2_bytes, detail::TensorF32Bytes(ck, "model.visual.merger.post_projection_norm.bias"));
    a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, "model.visual.merger.gate_proj", v.out_hidden_size, v.projection_intermediate_size, exl3, false, true));
    a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, "model.visual.merger.up_proj", v.out_hidden_size, v.projection_intermediate_size, exl3, false, true));
    a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, "model.visual.merger.down_proj", v.projection_intermediate_size, v.out_hidden_size, exl3, false, true));
  }

  // Release and evict every shard mmap + read_fd before pinning ~100+ GB in GTT (GitHub Issue #69).
  // Cached TensorInfo metadata remains valid in ck for Pass 2 upload-plan construction.
  RequireUnchangedGlm5NextShards(ck, shards);
  ck.EvictAndReleaseAll();
  const auto t_val = std::chrono::steady_clock::now();

  // Pass 2: allocate arenas and build deterministic shard-streamable upload plan (zero disk reads here).
  dw.arena0_moe_layers.reserve(moe_arena_bytes.size());
  for (size_t b : moe_arena_bytes) dw.arena0_moe_layers.emplace_back(b);
  dw.arena1_attn_head_vision = Glm5NextDeviceArena(a1_bytes);
  dw.arena2_small_embed = Glm5NextDeviceArena(a2_bytes);
  const auto t_alloc = std::chrono::steady_clock::now();

  std::vector<Glm5NextUploadOp> ops;
  ops.reserve(sum.total_tensors_validated);

  dw.embed_tokens_bf16 =
      detail::PlanTensorBf16(ck, dw.arena2_small_embed, "model.language_model.embed_tokens.weight", ops);
  dw.final_norm = detail::PlanTensorF32(ck, dw.arena2_small_embed, "model.language_model.norm.weight", ops);
  if (g.tie_word_embeddings) {
    const float* lm_f32 =
        detail::PlanTensorF32(ck, dw.arena1_attn_head_vision, "model.language_model.embed_tokens.weight", ops);
    dw.lm_head = {g.hidden_size, g.vocab_size, 0, nullptr, nullptr, nullptr, lm_f32, nullptr};
  } else {
    dw.lm_head = detail::PlanLinear(ck, dw.arena1_attn_head_vision, "lm_head", g.hidden_size, g.vocab_size, exl3,
                                    false, false, ops);
  }

  auto plan_mla = [&](const std::string& lp, Glm5NextDeviceMlaWeights& out) {
    const std::string ap = lp + "self_attn.";
    out.q_a_proj = detail::PlanLinear(ck, dw.arena1_attn_head_vision, ap + "q_a_proj", g.hidden_size, g.q_lora_rank, exl3, false, false, ops);
    out.q_a_norm = detail::PlanTensorF32(ck, dw.arena2_small_embed, ap + "q_a_layernorm.weight", ops);
    out.q_b_proj = detail::PlanLinear(ck, dw.arena1_attn_head_vision, ap + "q_b_proj", g.q_lora_rank, g.MlaQWidth(), exl3, false, false, ops);
    out.kv_a_proj = detail::PlanLinear(ck, dw.arena1_attn_head_vision, ap + "kv_a_proj_with_mqa", g.hidden_size, g.kv_lora_rank, exl3, false, false, ops);
    out.kv_a_norm = detail::PlanTensorF32(ck, dw.arena2_small_embed, ap + "kv_a_layernorm.weight", ops);
    detail::PlanSplitKvF16(ck, dw.arena2_small_embed, ap + "kv_b_proj.weight", g, out.w_uk_f16, out.w_uv_f16, ops);
    out.o_proj = detail::PlanLinear(ck, dw.arena1_attn_head_vision, ap + "o_proj", g.MlaVWidth(), g.hidden_size, exl3, false, false, ops);
    out.idx_wq_b = detail::PlanLinear(ck, dw.arena1_attn_head_vision, ap + "indexer.wq_b", g.q_lora_rank, g.IndexerQWidth(), exl3, false, false, ops);
    out.idx_wk_f16 = detail::PlanTensorF16(ck, dw.arena2_small_embed, ap + "indexer.wk.weight", ops);
    out.idx_k_norm_w = detail::PlanTensorF32(ck, dw.arena2_small_embed, ap + "indexer.k_norm.weight", ops);
    out.idx_k_norm_b = detail::PlanTensorF32(ck, dw.arena2_small_embed, ap + "indexer.k_norm.bias", ops);
    out.idx_weights_proj_f16 = detail::PlanTensorF16(ck, dw.arena2_small_embed, ap + "indexer.weights_proj.weight", ops);
    out.idx_compress_ape = detail::PlanTensorF32(ck, dw.arena2_small_embed, ap + "indexer.index_kpool_compress_ape", ops);
    out.idx_compress_gate_f16 = detail::PlanTensorF16(ck, dw.arena2_small_embed, ap + "indexer.index_kpool_compress_gate", ops);
  };

  size_t moe_arena_idx = 0;
  auto plan_moe = [&](const std::string& lp, Glm5NextDeviceMoeWeights& out) {
    const std::string mp = lp + "mlp.";
    Glm5NextDeviceArena& ma = dw.arena0_moe_layers[moe_arena_idx++];
    out.router_w_f16 = detail::PlanTensorF16(ck, dw.arena2_small_embed, mp + "gate.weight", ops);
    out.correction_bias = detail::PlanTensorF32(ck, dw.arena2_small_embed, mp + "gate.e_score_correction_bias", ops);
    out.has_shared = (g.n_shared_experts > 0);
    if (out.has_shared) {
      const int sw = g.n_shared_experts * g.moe_intermediate_size;
      out.shared.gate = detail::PlanLinear(ck, ma, mp + "shared_experts.gate_proj", g.hidden_size, sw, exl3, false, false, ops);
      out.shared.up = detail::PlanLinear(ck, ma, mp + "shared_experts.up_proj", g.hidden_size, sw, exl3, false, false, ops);
      out.shared.down = detail::PlanLinear(ck, ma, mp + "shared_experts.down_proj", sw, g.hidden_size, exl3, false, false, ops);
    }
    out.experts.resize(static_cast<size_t>(g.n_routed_experts));
    out.all_experts_exl3 = (g.n_routed_experts > 0);
    out.has_half_experts = false;
    out.all_k25 = !out.experts.empty();
    out.has_int_experts = false;
    for (int e = 0; e < g.n_routed_experts; ++e) {
      const std::string ep = mp + "experts." + std::to_string(e) + ".";
      auto& ex = out.experts[static_cast<size_t>(e)];
      ex.gate = detail::PlanLinear(ck, ma, ep + "gate_proj", g.hidden_size, g.moe_intermediate_size, exl3, true, false, ops);
      ex.up = detail::PlanLinear(ck, ma, ep + "up_proj", g.hidden_size, g.moe_intermediate_size, exl3, true, false, ops);
      ex.down = detail::PlanLinear(ck, ma, ep + "down_proj", g.moe_intermediate_size, g.hidden_size, exl3, true, false, ops);
      const bool all_q = ex.gate.IsExl3() && ex.up.IsExl3() && ex.down.IsExl3();
      out.all_experts_exl3 = out.all_experts_exl3 && all_q;
      for (int k : {ex.gate.k, ex.up.k, ex.down.k}) {
        if (k != 25) out.all_k25 = false;
        if (crucible::HalfDecodeK(k)) out.has_half_experts = true;
        else if (k >= 2 && k <= 8) out.has_int_experts = true;
      }
    }
    out.d_experts = dw.arena2_small_embed.UploadVector(out.experts);
  };

  dw.layers.resize(static_cast<size_t>(g.num_hidden_layers));
  for (int l = 0; l < g.num_hidden_layers; ++l) {
    const std::string lp = LayerPrefix(l);
    auto& dst = dw.layers[static_cast<size_t>(l)];
    dst.attn_kind = cfg.layer_types[static_cast<size_t>(l)];
    dst.mlp_kind = cfg.mlp_layer_types[static_cast<size_t>(l)];
    if (g.mhc) {
      dst.hc_attn.base = detail::PlanTensorF32(ck, dw.arena2_small_embed, lp + "hc_attn_base", ops);
      dst.hc_attn.fn_f16 = detail::PlanTensorF16(ck, dw.arena2_small_embed, lp + "hc_attn_fn", ops);
      dst.hc_attn.scale = detail::PlanTensorF32(ck, dw.arena2_small_embed, lp + "hc_attn_scale", ops);
      dst.hc_ffn.base = detail::PlanTensorF32(ck, dw.arena2_small_embed, lp + "hc_ffn_base", ops);
      dst.hc_ffn.fn_f16 = detail::PlanTensorF16(ck, dw.arena2_small_embed, lp + "hc_ffn_fn", ops);
      dst.hc_ffn.scale = detail::PlanTensorF32(ck, dw.arena2_small_embed, lp + "hc_ffn_scale", ops);
    }
    dst.input_norm = detail::PlanTensorF32(ck, dw.arena2_small_embed, lp + "input_layernorm.weight", ops);
    dst.post_attn_norm = detail::PlanTensorF32(ck, dw.arena2_small_embed, lp + "post_attention_layernorm.weight", ops);

    if (dst.attn_kind == LayerKind::kLinearKda) {
      const std::string ap = lp + "self_attn.";
      const int kw = g.KdaProjWidth();
      dst.kda.qkv_proj = detail::PlanLinear(ck, dw.arena1_attn_head_vision, ap + "qkv_proj", g.hidden_size, 3 * kw, exl3, false, false, ops);
      dst.kda.o_proj = detail::PlanLinear(ck, dw.arena1_attn_head_vision, ap + "o_proj", kw, g.hidden_size, exl3, false, false, ops);
      dst.kda.o_norm = detail::PlanTensorF32(ck, dw.arena2_small_embed, ap + "o_norm.weight", ops);
      dst.kda.o_norm_per_head = (ck.Info(ap + "o_norm.weight").shape[0] == g.kda_head_dim);
      dst.kda.f_rank = static_cast<int>(ck.Info(ap + "f_a_proj.weight").shape[0]);
      dst.kda.f_a_w_f16 = detail::PlanTensorF16(ck, dw.arena2_small_embed, ap + "f_a_proj.weight", ops);
      dst.kda.f_b_w_f16 = detail::PlanTensorF16(ck, dw.arena2_small_embed, ap + "f_b_proj.weight", ops);
      dst.kda.g_rank = static_cast<int>(ck.Info(ap + "g_a_proj.weight").shape[0]);
      dst.kda.g_a_w_f16 = detail::PlanTensorF16(ck, dw.arena2_small_embed, ap + "g_a_proj.weight", ops);
      dst.kda.g_b_w_f16 = detail::PlanTensorF16(ck, dw.arena2_small_embed, ap + "g_b_proj.weight", ops);
      dst.kda.a_log = detail::PlanTensorF32(ck, dw.arena2_small_embed, ap + "A_log", ops);
      dst.kda.b_proj_f16 = detail::PlanTensorF16(ck, dw.arena2_small_embed, ap + "b_proj.weight", ops);
      dst.kda.conv1d = detail::PlanTensorF32(ck, dw.arena2_small_embed, ap + "conv1d.weight", ops);
      dst.kda.dt_bias = detail::PlanTensorF32(ck, dw.arena2_small_embed, ap + "dt_bias", ops);
      dst.kda.dt_bias_per_head = (ck.Info(ap + "dt_bias").shape[0] == g.kda_num_heads);
    } else {
      plan_mla(lp, dst.mla);
    }

    if (dst.mlp_kind == MlpKind::kDense) {
      dst.dense_mlp.gate = detail::PlanLinear(ck, dw.arena1_attn_head_vision, lp + "mlp.gate_proj", g.hidden_size, g.intermediate_size, exl3, false, false, ops);
      dst.dense_mlp.up = detail::PlanLinear(ck, dw.arena1_attn_head_vision, lp + "mlp.up_proj", g.hidden_size, g.intermediate_size, exl3, false, false, ops);
      dst.dense_mlp.down = detail::PlanLinear(ck, dw.arena1_attn_head_vision, lp + "mlp.down_proj", g.intermediate_size, g.hidden_size, exl3, false, false, ops);
    } else {
      plan_moe(lp, dst.moe);
    }
  }

  dw.mtp_layers.resize(static_cast<size_t>(g.num_nextn_predict_layers));
  for (int m = 0; m < g.num_nextn_predict_layers; ++m) {
    const std::string lp = LayerPrefix(g.num_hidden_layers + m);
    auto& dst = dw.mtp_layers[static_cast<size_t>(m)];
    dst.enorm = detail::PlanTensorF32(ck, dw.arena2_small_embed, lp + "enorm.weight", ops);
    dst.hnorm = detail::PlanTensorF32(ck, dw.arena2_small_embed, lp + "hnorm.weight", ops);
    dst.eh_proj = detail::PlanLinear(ck, dw.arena1_attn_head_vision, lp + "eh_proj", 2 * g.hidden_size, g.hidden_size, exl3, false, false, ops);
    dst.shared_head_norm = detail::PlanTensorF32(ck, dw.arena2_small_embed, lp + "shared_head.norm.weight", ops);
    dst.input_norm = detail::PlanTensorF32(ck, dw.arena2_small_embed, lp + "input_layernorm.weight", ops);
    dst.post_attn_norm = detail::PlanTensorF32(ck, dw.arena2_small_embed, lp + "post_attention_layernorm.weight", ops);
    plan_mla(lp, dst.mla);
    plan_moe(lp, dst.moe);
  }

  if (cfg.has_vision) {
    const auto& v = cfg.vision;
    const int64_t qkv_rows64 = detail::CheckedMulInt64(3, v.hidden_size, "3*vision.hidden_size");
    if (qkv_rows64 <= 0 || qkv_rows64 > std::numeric_limits<int>::max() || v.hidden_size > kVisionMaxHiddenSize) {
      throw std::invalid_argument("glm5_next gpu: vision qkv width exceeds limits");
    }
    const int qkv_rows = static_cast<int>(qkv_rows64);
    dw.vision.loaded = true;
    dw.vision.patch_embed_w = detail::PlanTensorF32(ck, dw.arena2_small_embed, "model.visual.patch_embed.proj.weight", ops);
    dw.vision.patch_embed_b = detail::PlanTensorF32(ck, dw.arena2_small_embed, "model.visual.patch_embed.proj.bias", ops);
    dw.vision.blocks.resize(static_cast<size_t>(v.depth));
    for (int b = 0; b < v.depth; ++b) {
      const std::string bp = VisionBlockPrefix(b);
      auto& blk = dw.vision.blocks[static_cast<size_t>(b)];
      blk.norm1 = detail::PlanTensorF32(ck, dw.arena2_small_embed, bp + "norm1.weight", ops);
      blk.norm2 = detail::PlanTensorF32(ck, dw.arena2_small_embed, bp + "norm2.weight", ops);
      blk.q_norm = detail::PlanTensorF32(ck, dw.arena2_small_embed, bp + "attn.q_norm.weight", ops);
      blk.k_norm = detail::PlanTensorF32(ck, dw.arena2_small_embed, bp + "attn.k_norm.weight", ops);
      blk.q_norm_per_head = (ck.Info(bp + "attn.q_norm.weight").shape[0] == v.HeadDim());
      blk.k_norm_per_head = (ck.Info(bp + "attn.k_norm.weight").shape[0] == v.HeadDim());
      if (exl3 && ck.Has(bp + "attn.q_proj.trellis")) {
        blk.split_qkv = true;
        blk.q_proj = detail::PlanLinear(ck, dw.arena1_attn_head_vision, bp + "attn.q_proj", v.hidden_size, v.hidden_size, true, false, v.attention_bias, ops);
        blk.k_proj = detail::PlanLinear(ck, dw.arena1_attn_head_vision, bp + "attn.k_proj", v.hidden_size, v.hidden_size, true, false, v.attention_bias, ops);
        blk.v_proj = detail::PlanLinear(ck, dw.arena1_attn_head_vision, bp + "attn.v_proj", v.hidden_size, v.hidden_size, true, false, v.attention_bias, ops);
      } else {
        blk.split_qkv = false;
        blk.qkv_fused = detail::PlanLinear(ck, dw.arena1_attn_head_vision, bp + "attn.qkv", v.hidden_size, qkv_rows, false, false, v.attention_bias, ops);
      }
      blk.proj = detail::PlanLinear(ck, dw.arena1_attn_head_vision, bp + "attn.proj", v.hidden_size, v.hidden_size, exl3, false, v.attention_bias, ops);
      blk.mlp_gate = detail::PlanLinear(ck, dw.arena1_attn_head_vision, bp + "mlp.gate_proj", v.hidden_size, v.intermediate_size, exl3, false, v.attention_bias, ops);
      blk.mlp_up = detail::PlanLinear(ck, dw.arena1_attn_head_vision, bp + "mlp.up_proj", v.hidden_size, v.intermediate_size, exl3, false, v.attention_bias, ops);
      blk.mlp_down = detail::PlanLinear(ck, dw.arena1_attn_head_vision, bp + "mlp.down_proj", v.intermediate_size, v.hidden_size, exl3, false, v.attention_bias, ops);
    }
    dw.vision.post_layernorm = detail::PlanTensorF32(ck, dw.arena2_small_embed, "model.visual.post_layernorm.weight", ops);
    dw.vision.downsample_out_dim = static_cast<int>(ck.Info("model.visual.downsample.weight").shape[0]);
    dw.vision.downsample_w = detail::PlanTensorF32(ck, dw.arena2_small_embed, "model.visual.downsample.weight", ops);
    dw.vision.downsample_b = detail::PlanTensorF32(ck, dw.arena2_small_embed, "model.visual.downsample.bias", ops);
    dw.vision.merger_proj = detail::PlanLinear(ck, dw.arena1_attn_head_vision, "model.visual.merger.proj",
                                               dw.vision.downsample_out_dim, v.out_hidden_size, exl3, false, true, ops);
    dw.vision.merger_post_norm_w = detail::PlanTensorF32(ck, dw.arena2_small_embed, "model.visual.merger.post_projection_norm.weight", ops);
    dw.vision.merger_post_norm_b = detail::PlanTensorF32(ck, dw.arena2_small_embed, "model.visual.merger.post_projection_norm.bias", ops);
    dw.vision.merger_gate = detail::PlanLinear(ck, dw.arena1_attn_head_vision, "model.visual.merger.gate_proj", v.out_hidden_size, v.projection_intermediate_size, exl3, false, true, ops);
    dw.vision.merger_up = detail::PlanLinear(ck, dw.arena1_attn_head_vision, "model.visual.merger.up_proj", v.out_hidden_size, v.projection_intermediate_size, exl3, false, true, ops);
    dw.vision.merger_down = detail::PlanLinear(ck, dw.arena1_attn_head_vision, "model.visual.merger.down_proj", v.projection_intermediate_size, v.out_hidden_size, exl3, false, true, ops);
  }

  // Pass 3: stream one shard at a time in ascending file-offset order with bounded staging + POSIX_FADV_DONTNEED.
  Glm5NextStreamConfig scfg;
  const unsigned hw = std::thread::hardware_concurrency();
  scfg.num_workers = static_cast<int>(std::clamp(hw > 0 ? hw : 4u, 1u, 4u));
  scfg.stage_bytes = size_t(16) << 20;
  scfg.window_bytes = size_t(64) << 20;
  detail::HipPinnedStages gpu_stages(scfg.num_workers, scfg.stage_bytes);
  detail::HipDeviceStreamSink gpu_sink(scfg.num_workers);
  const Glm5NextStreamStats st_stats = ExecuteGlm5NextStreamPlan(dir, ops, scfg, gpu_sink, &gpu_stages, &shards);

  const auto t_done = std::chrono::steady_clock::now();
  const double val_s = std::chrono::duration<double>(t_val - t_start).count();
  const double alloc_s = std::chrono::duration<double>(t_alloc - t_val).count();
  const double up_s = std::chrono::duration<double>(t_done - t_alloc).count();
  const double gb = static_cast<double>(st_stats.bytes_read) / 1e9;
  const double gbps = up_s > 1e-6 ? (gb / up_s) : 0.0;
  std::fprintf(stderr,
               "glm5next load: validate=%.2fs alloc=%.2fs upload=%.2fs (%.2f GB, %zu shards, %.2f GB/s, "
               "workers=%d, max_fds=%zu, fadvise=%zu)\n",
               val_s, alloc_s, up_s, gb, st_stats.shards_loaded, gbps, scfg.num_workers,
               st_stats.max_open_shard_fds, st_stats.fadvise_dontneed_calls);

  return dw;
}

}  // namespace crucible::glm5next
