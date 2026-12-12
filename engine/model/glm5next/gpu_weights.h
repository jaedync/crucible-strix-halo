// 3-arena HIP device weight allocator and checkpoint loader for GLM-5.3-Flash (glm5_next).
// Streams validated safetensors (EXL3 mul1 K=2..8 + K2.5/K3.5 routed experts, or dense BF16/F16/F32)
// into contiguous 256B-aligned arenas to avoid KFD vm.max_map_count pressure on 128 GB UMA.
#pragma once

#include "../../exl3/decode_support.h"
#include "../../exl3/kernels/lane_window.h"
#include "../../exl3/safetensors.h"
#include "../../gfx1151/common.h"
#include "arena_plan.h"
#include "config.h"
#include "gpu_state.h"
#include "pack_reader.h"
#include "tensors.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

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
      (void)hipFree(base);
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

  // Optional GPU-quantized 2-bit coarse MTP draft head (170 MiB, fail-soft, off under CRUCIBLE_EXACT=1).
  Glm5NextDeviceArena arena_draft_q2;
  uint4* draft_head_q2_words = nullptr;    // [vocab_size * 64] uint4
  __half* draft_head_q2_scales = nullptr;  // [vocab_size * 64] half
  float* draft_head_q2_maxima = nullptr;   // [16 * (vocab_size / 128)] float
  int* draft_head_q2_chosen = nullptr;     // [16 * 8] int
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
    if ((in_dim % 128) != 0 || (out_dim % 128) != 0) {
      throw std::invalid_argument("glm5_next gpu_weights: EXL3 matrix dims must be multiples of 128 on " + prefix);
    }
    const st::TensorInfo tr = ck.Info(prefix + ".trellis");
    const int k = Glm5NextTrellisK(tr.shape[2], allow_half_width);
    if (k == 0) throw std::runtime_error("glm5_next gpu_weights: unsupported EXL3 K on " + prefix);
    const size_t n_tiles = CheckedMulBytes(static_cast<size_t>(in_dim / 16), static_cast<size_t>(out_dim / 16));
    const size_t tile_bytes = CheckedMulBytes(static_cast<size_t>(crucible::TileDwords(k)), sizeof(uint32_t));
    total = CheckedAddBytes(total, Align256(CheckedMulBytes(n_tiles, tile_bytes)));
    total = CheckedAddBytes(total, Align256(CheckedMulBytes(static_cast<size_t>(in_dim), sizeof(uint16_t))));
    total = CheckedAddBytes(total, Align256(CheckedMulBytes(static_cast<size_t>(out_dim), sizeof(uint16_t))));
  } else {
    total = CheckedAddBytes(total, Align256(CheckedMul3(static_cast<size_t>(out_dim), static_cast<size_t>(in_dim),
                                                        sizeof(float))));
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

inline uint16_t HostF32ToF16Bits(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  const uint32_t exp = (u >> 23) & 0xFFu;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (e <= 0) {
    if (e < -10) return sign;
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - e;
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t rounded = (m + half_bit - 1u + ((m >> shift) & 1u)) >> shift;
    return static_cast<uint16_t>(sign | rounded);
  }
  const uint32_t rounded = mant + 0x0FFFu + ((mant >> 13) & 1u);
  if (rounded & 0x800000u) {
    if (e + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e + 1) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (rounded >> 13));
}

inline const __half* UploadTensorF16(st::Checkpoint& ck, Glm5NextDeviceArena& arena, const std::string& name) {
  const st::TensorInfo ti = ck.Info(name);
  const size_t elems = TensorElemCount(ti, name);
  if (ti.dtype == "F16") {
    return reinterpret_cast<const __half*>(arena.UploadRaw(ck.Data(name), CheckedMulBytes(elems, sizeof(uint16_t))));
  }
  const auto f32 = LoadTensorF32(ck, name, elems);
  std::vector<uint16_t> f16(elems);
  for (size_t i = 0; i < elems; ++i) f16[i] = HostF32ToF16Bits(f32[i]);
  return reinterpret_cast<const __half*>(arena.UploadVector(f16));
}

inline const uint16_t* UploadTensorBf16(st::Checkpoint& ck, Glm5NextDeviceArena& arena, const std::string& name) {
  const st::TensorInfo ti = ck.Info(name);
  const size_t elems = TensorElemCount(ti, name);
  if (ti.dtype == "BF16") {
    return reinterpret_cast<const uint16_t*>(arena.UploadRaw(ck.Data(name), CheckedMulBytes(elems, sizeof(uint16_t))));
  }
  const auto f32 = LoadTensorF32(ck, name, elems);
  std::vector<uint16_t> bf16(elems);
  for (size_t i = 0; i < elems; ++i) {
    uint32_t u = 0;
    std::memcpy(&u, &f32[i], 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
      bf16[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
    } else {
      bf16[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
  }
  return arena.UploadVector(bf16);
}

inline const float* UploadTensorF32(st::Checkpoint& ck, Glm5NextDeviceArena& arena, const std::string& name) {
  const st::TensorInfo ti = ck.Info(name);
  const size_t elems = TensorElemCount(ti, name);
  const auto host = LoadTensorF32(ck, name, elems);
  return arena.UploadVector(host);
}

inline Glm5NextLinearRef UploadLinear(st::Checkpoint& ck, Glm5NextDeviceArena& arena, const std::string& prefix,
                                      int in_dim, int out_dim, bool exl3, bool allow_half_width, bool check_bias) {
  Glm5NextLinearRef ref;
  ref.in_dim = in_dim;
  ref.out_dim = out_dim;
  if (exl3 && ck.Has(prefix + ".trellis")) {
    const st::TensorInfo tr = ck.Info(prefix + ".trellis");
    const int k = Glm5NextTrellisK(tr.shape[2], allow_half_width);
    if (k == 0) throw std::runtime_error("glm5_next gpu_weights: invalid EXL3 K on " + prefix);
    ref.k = k;
    const size_t n_tiles = CheckedMulBytes(static_cast<size_t>(in_dim / 16), static_cast<size_t>(out_dim / 16));
    const size_t t_dwords = static_cast<size_t>(crucible::TileDwords(k));
    std::vector<uint32_t> repacked(CheckedMulBytes(n_tiles, t_dwords));
    RepackExl3TrellisToCrucible(ck.Data(prefix + ".trellis"), in_dim, out_dim, k, repacked.data());
    ref.tiles = arena.UploadVector(repacked);
    ref.suh = reinterpret_cast<const __half*>(
        arena.UploadRaw(ck.Data(prefix + ".suh"), CheckedMulBytes(static_cast<size_t>(in_dim), sizeof(uint16_t))));
    ref.svh = reinterpret_cast<const __half*>(
        arena.UploadRaw(ck.Data(prefix + ".svh"), CheckedMulBytes(static_cast<size_t>(out_dim), sizeof(uint16_t))));
  } else {
    ref.k = 0;
    ref.dense_w = UploadTensorF32(ck, arena, prefix + ".weight");
  }
  if (check_bias && ck.Has(prefix + ".bias")) {
    ref.bias = UploadTensorF32(ck, arena, prefix + ".bias");
  }
  return ref;
}

inline void UploadSplitKvF16(st::Checkpoint& ck, Glm5NextDeviceArena& arena, const std::string& name,
                             const Glm5NextGeometry& g, const __half*& out_w_uk, const __half*& out_w_uv) {
  const int H = g.num_attention_heads;
  const int Dk = g.qk_nope_head_dim;
  const int Dv = g.v_head_dim;
  const int R = g.kv_lora_rank;
  const size_t total = CheckedMul3(static_cast<size_t>(H), static_cast<size_t>(Dk + Dv), static_cast<size_t>(R));
  const st::TensorInfo ti = ck.Info(name);

  std::vector<uint16_t> uk(CheckedMul3(static_cast<size_t>(H), static_cast<size_t>(Dk), static_cast<size_t>(R)));
  std::vector<uint16_t> uv(CheckedMul3(static_cast<size_t>(H), static_cast<size_t>(Dv), static_cast<size_t>(R)));
  if (ti.dtype == "F16") {
    const auto* raw = reinterpret_cast<const uint16_t*>(ck.Data(name));
    for (int h = 0; h < H; ++h) {
      const uint16_t* src = raw + static_cast<size_t>(h) * static_cast<size_t>(Dk + Dv) * static_cast<size_t>(R);
      std::memcpy(uk.data() + static_cast<size_t>(h) * static_cast<size_t>(Dk) * static_cast<size_t>(R), src,
                  static_cast<size_t>(Dk) * static_cast<size_t>(R) * sizeof(uint16_t));
      std::memcpy(uv.data() + static_cast<size_t>(h) * static_cast<size_t>(Dv) * static_cast<size_t>(R),
                  src + static_cast<size_t>(Dk) * static_cast<size_t>(R),
                  static_cast<size_t>(Dv) * static_cast<size_t>(R) * sizeof(uint16_t));
    }
  } else {
    const auto full = LoadTensorF32(ck, name, total);
    for (int h = 0; h < H; ++h) {
      const float* src = full.data() + static_cast<size_t>(h) * static_cast<size_t>(Dk + Dv) * static_cast<size_t>(R);
      uint16_t* duk = uk.data() + static_cast<size_t>(h) * static_cast<size_t>(Dk) * static_cast<size_t>(R);
      uint16_t* duv = uv.data() + static_cast<size_t>(h) * static_cast<size_t>(Dv) * static_cast<size_t>(R);
      for (size_t i = 0; i < static_cast<size_t>(Dk) * static_cast<size_t>(R); ++i) duk[i] = HostF32ToF16Bits(src[i]);
      const float* src_v = src + static_cast<size_t>(Dk) * static_cast<size_t>(R);
      for (size_t i = 0; i < static_cast<size_t>(Dv) * static_cast<size_t>(R); ++i) duv[i] = HostF32ToF16Bits(src_v[i]);
    }
  }
  out_w_uk = reinterpret_cast<const __half*>(arena.UploadVector(uk));
  out_w_uv = reinterpret_cast<const __half*>(arena.UploadVector(uv));
}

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

  st::Checkpoint ck(dir);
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
        a1_bytes = CheckedAddBytes(a1_bytes, detail::LinearUploadBytes(ck, bp + "attn.qkv", v.hidden_size, 3 * v.hidden_size, false, false, v.attention_bias));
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

  // Pass 2: allocate arenas and upload all tensors.
  dw.arena0_moe_layers.reserve(moe_arena_bytes.size());
  for (size_t b : moe_arena_bytes) dw.arena0_moe_layers.emplace_back(b);
  dw.arena1_attn_head_vision = Glm5NextDeviceArena(a1_bytes);
  dw.arena2_small_embed = Glm5NextDeviceArena(a2_bytes);

  dw.embed_tokens_bf16 =
      detail::UploadTensorBf16(ck, dw.arena2_small_embed, "model.language_model.embed_tokens.weight");
  dw.final_norm = detail::UploadTensorF32(ck, dw.arena2_small_embed, "model.language_model.norm.weight");
  if (g.tie_word_embeddings) {
    const float* lm_f32 =
        detail::UploadTensorF32(ck, dw.arena1_attn_head_vision, "model.language_model.embed_tokens.weight");
    dw.lm_head = {g.hidden_size, g.vocab_size, 0, nullptr, nullptr, nullptr, lm_f32, nullptr};
  } else {
    dw.lm_head = detail::UploadLinear(ck, dw.arena1_attn_head_vision, "lm_head", g.hidden_size, g.vocab_size, exl3,
                                      false, false);
  }

  auto upload_mla = [&](const std::string& lp, Glm5NextDeviceMlaWeights& out) {
    const std::string ap = lp + "self_attn.";
    out.q_a_proj = detail::UploadLinear(ck, dw.arena1_attn_head_vision, ap + "q_a_proj", g.hidden_size, g.q_lora_rank, exl3, false, false);
    out.q_a_norm = detail::UploadTensorF32(ck, dw.arena2_small_embed, ap + "q_a_layernorm.weight");
    out.q_b_proj = detail::UploadLinear(ck, dw.arena1_attn_head_vision, ap + "q_b_proj", g.q_lora_rank, g.MlaQWidth(), exl3, false, false);
    out.kv_a_proj = detail::UploadLinear(ck, dw.arena1_attn_head_vision, ap + "kv_a_proj_with_mqa", g.hidden_size, g.kv_lora_rank, exl3, false, false);
    out.kv_a_norm = detail::UploadTensorF32(ck, dw.arena2_small_embed, ap + "kv_a_layernorm.weight");
    detail::UploadSplitKvF16(ck, dw.arena2_small_embed, ap + "kv_b_proj.weight", g, out.w_uk_f16, out.w_uv_f16);
    out.o_proj = detail::UploadLinear(ck, dw.arena1_attn_head_vision, ap + "o_proj", g.MlaVWidth(), g.hidden_size, exl3, false, false);
    out.idx_wq_b = detail::UploadLinear(ck, dw.arena1_attn_head_vision, ap + "indexer.wq_b", g.q_lora_rank, g.IndexerQWidth(), exl3, false, false);
    out.idx_wk_f16 = detail::UploadTensorF16(ck, dw.arena2_small_embed, ap + "indexer.wk.weight");
    out.idx_k_norm_w = detail::UploadTensorF32(ck, dw.arena2_small_embed, ap + "indexer.k_norm.weight");
    out.idx_k_norm_b = detail::UploadTensorF32(ck, dw.arena2_small_embed, ap + "indexer.k_norm.bias");
    out.idx_weights_proj_f16 = detail::UploadTensorF16(ck, dw.arena2_small_embed, ap + "indexer.weights_proj.weight");
    out.idx_compress_ape = detail::UploadTensorF32(ck, dw.arena2_small_embed, ap + "indexer.index_kpool_compress_ape");
    out.idx_compress_gate_f16 = detail::UploadTensorF16(ck, dw.arena2_small_embed, ap + "indexer.index_kpool_compress_gate");
  };

  size_t moe_arena_idx = 0;
  auto upload_moe = [&](const std::string& lp, Glm5NextDeviceMoeWeights& out) {
    const std::string mp = lp + "mlp.";
    Glm5NextDeviceArena& ma = dw.arena0_moe_layers[moe_arena_idx++];
    out.router_w_f16 = detail::UploadTensorF16(ck, dw.arena2_small_embed, mp + "gate.weight");
    out.correction_bias = detail::UploadTensorF32(ck, dw.arena2_small_embed, mp + "gate.e_score_correction_bias");
    out.has_shared = (g.n_shared_experts > 0);
    if (out.has_shared) {
      const int sw = g.n_shared_experts * g.moe_intermediate_size;
      out.shared.gate = detail::UploadLinear(ck, ma, mp + "shared_experts.gate_proj", g.hidden_size, sw, exl3, false, false);
      out.shared.up = detail::UploadLinear(ck, ma, mp + "shared_experts.up_proj", g.hidden_size, sw, exl3, false, false);
      out.shared.down = detail::UploadLinear(ck, ma, mp + "shared_experts.down_proj", sw, g.hidden_size, exl3, false, false);
    }
    out.experts.resize(static_cast<size_t>(g.n_routed_experts));
    out.all_experts_exl3 = (g.n_routed_experts > 0);
    out.has_half_experts = false;
    out.all_k25 = !out.experts.empty();
    out.has_int_experts = false;
    for (int e = 0; e < g.n_routed_experts; ++e) {
      const std::string ep = mp + "experts." + std::to_string(e) + ".";
      auto& ex = out.experts[static_cast<size_t>(e)];
      ex.gate = detail::UploadLinear(ck, ma, ep + "gate_proj", g.hidden_size, g.moe_intermediate_size, exl3, true, false);
      ex.up = detail::UploadLinear(ck, ma, ep + "up_proj", g.hidden_size, g.moe_intermediate_size, exl3, true, false);
      ex.down = detail::UploadLinear(ck, ma, ep + "down_proj", g.moe_intermediate_size, g.hidden_size, exl3, true, false);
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
      dst.hc_attn.base = detail::UploadTensorF32(ck, dw.arena2_small_embed, lp + "hc_attn_base");
      dst.hc_attn.fn_f16 = detail::UploadTensorF16(ck, dw.arena2_small_embed, lp + "hc_attn_fn");
      dst.hc_attn.scale = detail::UploadTensorF32(ck, dw.arena2_small_embed, lp + "hc_attn_scale");
      dst.hc_ffn.base = detail::UploadTensorF32(ck, dw.arena2_small_embed, lp + "hc_ffn_base");
      dst.hc_ffn.fn_f16 = detail::UploadTensorF16(ck, dw.arena2_small_embed, lp + "hc_ffn_fn");
      dst.hc_ffn.scale = detail::UploadTensorF32(ck, dw.arena2_small_embed, lp + "hc_ffn_scale");
    }
    dst.input_norm = detail::UploadTensorF32(ck, dw.arena2_small_embed, lp + "input_layernorm.weight");
    dst.post_attn_norm = detail::UploadTensorF32(ck, dw.arena2_small_embed, lp + "post_attention_layernorm.weight");

    if (dst.attn_kind == LayerKind::kLinearKda) {
      const std::string ap = lp + "self_attn.";
      const int kw = g.KdaProjWidth();
      dst.kda.qkv_proj = detail::UploadLinear(ck, dw.arena1_attn_head_vision, ap + "qkv_proj", g.hidden_size, 3 * kw, exl3, false, false);
      dst.kda.o_proj = detail::UploadLinear(ck, dw.arena1_attn_head_vision, ap + "o_proj", kw, g.hidden_size, exl3, false, false);
      dst.kda.o_norm = detail::UploadTensorF32(ck, dw.arena2_small_embed, ap + "o_norm.weight");
      dst.kda.o_norm_per_head = (ck.Info(ap + "o_norm.weight").shape[0] == g.kda_head_dim);
      dst.kda.f_rank = static_cast<int>(ck.Info(ap + "f_a_proj.weight").shape[0]);
      dst.kda.f_a_w_f16 = detail::UploadTensorF16(ck, dw.arena2_small_embed, ap + "f_a_proj.weight");
      dst.kda.f_b_w_f16 = detail::UploadTensorF16(ck, dw.arena2_small_embed, ap + "f_b_proj.weight");
      dst.kda.g_rank = static_cast<int>(ck.Info(ap + "g_a_proj.weight").shape[0]);
      dst.kda.g_a_w_f16 = detail::UploadTensorF16(ck, dw.arena2_small_embed, ap + "g_a_proj.weight");
      dst.kda.g_b_w_f16 = detail::UploadTensorF16(ck, dw.arena2_small_embed, ap + "g_b_proj.weight");
      dst.kda.a_log = detail::UploadTensorF32(ck, dw.arena2_small_embed, ap + "A_log");
      dst.kda.b_proj_f16 = detail::UploadTensorF16(ck, dw.arena2_small_embed, ap + "b_proj.weight");
      dst.kda.conv1d = detail::UploadTensorF32(ck, dw.arena2_small_embed, ap + "conv1d.weight");
      dst.kda.dt_bias = detail::UploadTensorF32(ck, dw.arena2_small_embed, ap + "dt_bias");
      dst.kda.dt_bias_per_head = (ck.Info(ap + "dt_bias").shape[0] == g.kda_num_heads);
    } else {
      upload_mla(lp, dst.mla);
    }

    if (dst.mlp_kind == MlpKind::kDense) {
      dst.dense_mlp.gate = detail::UploadLinear(ck, dw.arena1_attn_head_vision, lp + "mlp.gate_proj", g.hidden_size, g.intermediate_size, exl3, false, false);
      dst.dense_mlp.up = detail::UploadLinear(ck, dw.arena1_attn_head_vision, lp + "mlp.up_proj", g.hidden_size, g.intermediate_size, exl3, false, false);
      dst.dense_mlp.down = detail::UploadLinear(ck, dw.arena1_attn_head_vision, lp + "mlp.down_proj", g.intermediate_size, g.hidden_size, exl3, false, false);
    } else {
      upload_moe(lp, dst.moe);
    }
  }

  dw.mtp_layers.resize(static_cast<size_t>(g.num_nextn_predict_layers));
  for (int m = 0; m < g.num_nextn_predict_layers; ++m) {
    const std::string lp = LayerPrefix(g.num_hidden_layers + m);
    auto& dst = dw.mtp_layers[static_cast<size_t>(m)];
    dst.enorm = detail::UploadTensorF32(ck, dw.arena2_small_embed, lp + "enorm.weight");
    dst.hnorm = detail::UploadTensorF32(ck, dw.arena2_small_embed, lp + "hnorm.weight");
    dst.eh_proj = detail::UploadLinear(ck, dw.arena1_attn_head_vision, lp + "eh_proj", 2 * g.hidden_size, g.hidden_size, exl3, false, false);
    dst.shared_head_norm = detail::UploadTensorF32(ck, dw.arena2_small_embed, lp + "shared_head.norm.weight");
    dst.input_norm = detail::UploadTensorF32(ck, dw.arena2_small_embed, lp + "input_layernorm.weight");
    dst.post_attn_norm = detail::UploadTensorF32(ck, dw.arena2_small_embed, lp + "post_attention_layernorm.weight");
    upload_mla(lp, dst.mla);
    upload_moe(lp, dst.moe);
  }

  if (cfg.has_vision) {
    const auto& v = cfg.vision;
    dw.vision.loaded = true;
    dw.vision.patch_embed_w = detail::UploadTensorF32(ck, dw.arena2_small_embed, "model.visual.patch_embed.proj.weight");
    dw.vision.patch_embed_b = detail::UploadTensorF32(ck, dw.arena2_small_embed, "model.visual.patch_embed.proj.bias");
    dw.vision.blocks.resize(static_cast<size_t>(v.depth));
    for (int b = 0; b < v.depth; ++b) {
      const std::string bp = VisionBlockPrefix(b);
      auto& blk = dw.vision.blocks[static_cast<size_t>(b)];
      blk.norm1 = detail::UploadTensorF32(ck, dw.arena2_small_embed, bp + "norm1.weight");
      blk.norm2 = detail::UploadTensorF32(ck, dw.arena2_small_embed, bp + "norm2.weight");
      blk.q_norm = detail::UploadTensorF32(ck, dw.arena2_small_embed, bp + "attn.q_norm.weight");
      blk.k_norm = detail::UploadTensorF32(ck, dw.arena2_small_embed, bp + "attn.k_norm.weight");
      blk.q_norm_per_head = (ck.Info(bp + "attn.q_norm.weight").shape[0] == v.HeadDim());
      blk.k_norm_per_head = (ck.Info(bp + "attn.k_norm.weight").shape[0] == v.HeadDim());
      if (exl3 && ck.Has(bp + "attn.q_proj.trellis")) {
        blk.split_qkv = true;
        blk.q_proj = detail::UploadLinear(ck, dw.arena1_attn_head_vision, bp + "attn.q_proj", v.hidden_size, v.hidden_size, true, false, v.attention_bias);
        blk.k_proj = detail::UploadLinear(ck, dw.arena1_attn_head_vision, bp + "attn.k_proj", v.hidden_size, v.hidden_size, true, false, v.attention_bias);
        blk.v_proj = detail::UploadLinear(ck, dw.arena1_attn_head_vision, bp + "attn.v_proj", v.hidden_size, v.hidden_size, true, false, v.attention_bias);
      } else {
        blk.split_qkv = false;
        blk.qkv_fused = detail::UploadLinear(ck, dw.arena1_attn_head_vision, bp + "attn.qkv", v.hidden_size, 3 * v.hidden_size, false, false, v.attention_bias);
      }
      blk.proj = detail::UploadLinear(ck, dw.arena1_attn_head_vision, bp + "attn.proj", v.hidden_size, v.hidden_size, exl3, false, v.attention_bias);
      blk.mlp_gate = detail::UploadLinear(ck, dw.arena1_attn_head_vision, bp + "mlp.gate_proj", v.hidden_size, v.intermediate_size, exl3, false, v.attention_bias);
      blk.mlp_up = detail::UploadLinear(ck, dw.arena1_attn_head_vision, bp + "mlp.up_proj", v.hidden_size, v.intermediate_size, exl3, false, v.attention_bias);
      blk.mlp_down = detail::UploadLinear(ck, dw.arena1_attn_head_vision, bp + "mlp.down_proj", v.intermediate_size, v.hidden_size, exl3, false, v.attention_bias);
    }
    dw.vision.post_layernorm = detail::UploadTensorF32(ck, dw.arena2_small_embed, "model.visual.post_layernorm.weight");
    dw.vision.downsample_out_dim = static_cast<int>(ck.Info("model.visual.downsample.weight").shape[0]);
    dw.vision.downsample_w = detail::UploadTensorF32(ck, dw.arena2_small_embed, "model.visual.downsample.weight");
    dw.vision.downsample_b = detail::UploadTensorF32(ck, dw.arena2_small_embed, "model.visual.downsample.bias");
    dw.vision.merger_proj = detail::UploadLinear(ck, dw.arena1_attn_head_vision, "model.visual.merger.proj",
                                                 dw.vision.downsample_out_dim, v.out_hidden_size, exl3, false, true);
    dw.vision.merger_post_norm_w = detail::UploadTensorF32(ck, dw.arena2_small_embed, "model.visual.merger.post_projection_norm.weight");
    dw.vision.merger_post_norm_b = detail::UploadTensorF32(ck, dw.arena2_small_embed, "model.visual.merger.post_projection_norm.bias");
    dw.vision.merger_gate = detail::UploadLinear(ck, dw.arena1_attn_head_vision, "model.visual.merger.gate_proj", v.out_hidden_size, v.projection_intermediate_size, exl3, false, true);
    dw.vision.merger_up = detail::UploadLinear(ck, dw.arena1_attn_head_vision, "model.visual.merger.up_proj", v.out_hidden_size, v.projection_intermediate_size, exl3, false, true);
    dw.vision.merger_down = detail::UploadLinear(ck, dw.arena1_attn_head_vision, "model.visual.merger.down_proj", v.projection_intermediate_size, v.out_hidden_size, exl3, false, true);
  }

  return dw;
}

}  // namespace crucible::glm5next
