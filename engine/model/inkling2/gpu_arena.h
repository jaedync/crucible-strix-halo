// 3-arena HIP device weight allocator and uploader for inkling2_loop (gfx1151).
// Prevents KFD vm.max_map_count pressure by consolidating all weights into:
//   - Arena 0: one contiguous 256B-aligned device buffer per physical layer (MoE experts)
//   - Arena 1: one contiguous 256B-aligned device buffer (all attention linears + unembed)
//   - Arena 2: one contiguous 256B-aligned device buffer (QuantEmbedding/embed + dense/FP32 tensors)
#pragma once

#include "../../gfx1151/common.h"
#include "arena_plan.h"
#include "cpu_forward.h"
#include "geometry.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace crucible::inkling2 {

struct DeviceArena {
  uint8_t* base = nullptr;
  size_t capacity = 0;
  size_t offset = 0;

  DeviceArena() = default;
  explicit DeviceArena(size_t bytes) : capacity(Align256(bytes)), offset(0) {
    if (capacity > 0) HIP_OK(hipMalloc(&base, capacity));
  }
  ~DeviceArena() { Release(); }

  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;
  DeviceArena(DeviceArena&& o) noexcept : base(o.base), capacity(o.capacity), offset(o.offset) {
    o.base = nullptr;
    o.capacity = 0;
    o.offset = 0;
  }
  DeviceArena& operator=(DeviceArena&& o) noexcept {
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
      throw std::runtime_error("inkling2: DeviceArena capacity exceeded");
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
    if (!src) throw std::invalid_argument("inkling2: null source pointer in DeviceArena::UploadRaw");
    uint8_t* dst = AllocBytes(bytes);
    HIP_OK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
    return dst;
  }

  bool Contains(const void* ptr) const noexcept {
    if (!base || !ptr) return false;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    return p >= b && p < b + capacity;
  }
};

// Linear weight reference supporting both Crucible EXL3 mul1 (K = 2..8) and dense FP32.
struct Inkling2LinearRef {
  int in_dim = 0;
  int out_dim = 0;
  int k = 0;  // 0 => dense FP32; 2..8 => EXL3 mul1 tiles/suh/svh
  const uint32_t* tiles = nullptr;
  const __half* suh = nullptr;
  const __half* svh = nullptr;
  const float* dense_w = nullptr;  // [out_dim, in_dim] FP32 row-major

  const uint16_t* bf16_w = nullptr;
  const __half* f16_w = nullptr;
  bool IsExl3() const noexcept { return k > 0 && tiles != nullptr; }
};

struct DevicePrepMatrix {
  const void* data = nullptr;
  PrepType type = PrepType::kF32;
};

struct DeviceMessageGate {
  DevicePrepMatrix down;          // [rank, 2*D]
  DevicePrepMatrix gain, forget;  // [rank, D]
};

inline DevicePrepMatrix UploadPrepMatrix(DeviceArena& arena, st::Checkpoint* ck, const std::string& name,
                                         const std::vector<float>& host, size_t rank = 0) {
  const auto type = ck ? PrepDtype(ck->Info(name).dtype) : PrepType::kF32;
  const size_t width = PrepBytes(type);
  size_t bytes = CheckedMulBytes(host.size(), width);
  const auto* data = ck ? ck->Data(name, &bytes) : reinterpret_cast<const uint8_t*>(host.data());
  if (bytes != CheckedMulBytes(host.size(), width)) throw std::invalid_argument("inkling2: wrong size for " + name);
  if (!rank) return {arena.UploadRaw(data, bytes), type};
  if (host.size() % rank) throw std::invalid_argument("inkling2: invalid controller rank");
  return {arena.UploadVector(TransposePrep(data, host.size() / rank, rank, width)), type};
}

inline Inkling2LinearRef UploadDenseLinear(DeviceArena& arena, st::Checkpoint* ck, const std::string& name,
                                           const std::vector<float>& host, int in, int out) {
  const auto matrix = UploadPrepMatrix(arena, ck, name, host);
  Inkling2LinearRef lin{};
  lin.in_dim = in;
  lin.out_dim = out;
  switch (matrix.type) {
    case PrepType::kF32: lin.dense_w = static_cast<const float*>(matrix.data); break;
    case PrepType::kBf16: lin.bf16_w = static_cast<const uint16_t*>(matrix.data); break;
    case PrepType::kF16: lin.f16_w = static_cast<const __half*>(matrix.data); break;
  }
  return lin;
}

struct DeviceExl3Expert {
  Inkling2LinearRef gate;
  Inkling2LinearRef up;
  Inkling2LinearRef down;
};

struct DeviceBlockFp {
  const uint8_t* values = nullptr;
  const uint8_t* scales = nullptr;
  const float* outer = nullptr;  // NVFP4 per-expert multiplier; null for MXFP8.
};

struct DeviceLayerWeights {
  bool is_full = false;
  bool is_loop = false;

  const float* attn_query = nullptr;
  const float* mlp_query = nullptr;

  const float* input_norm = nullptr;
  const float* q_input_norm = nullptr;
  const float* k_input_norm = nullptr;
  const float* v_input_norm = nullptr;
  const float* mlp_norm = nullptr;

  Inkling2LinearRef wq, wk, wv, wo, gate_attn, wr;
  const float* sink_proj = nullptr;   // [q_heads, D]
  const float* q_clip_s = nullptr;    // [q_heads * head_dim]
  const float* rel_clip_s = nullptr;  // [q_heads * d_rel]
  const float* rel_proj = nullptr;    // [d_rel, rel_ext]

  const float* k_sconv_w = nullptr;
  const float* k_sconv_dyn = nullptr;
  const float* v_sconv_w = nullptr;
  const float* v_sconv_dyn = nullptr;
  const float* post_attn_conv = nullptr;
  const float* post_mlp_conv = nullptr;

  DevicePrepMatrix router_w;          // [E, D]
  const float* router_bias = nullptr;  // [E]

  // Arena 0: either dense [E, 2*I, D] + [E, D, I] or EXL3 per-expert refs.
  const float* dense_gate_up = nullptr;
  const float* dense_down = nullptr;
  const DeviceExl3Expert* exl3_experts = nullptr;  // device array indexed by the router
  int exl3_moe_min_k = 0;
  int exl3_moe_max_k = crucible::kMaxWideDecodeK;
  DeviceBlockFp block_gu, block_down;

  DeviceMessageGate ctrl_q, ctrl_k, ctrl_v, ctrl_mlp;
};

struct Inkling2DeviceWeights {
  Inkling2Geometry geom;
  std::vector<DeviceArena> arena0_moe_layers;  // 1 contiguous allocation per physical layer
  DeviceArena arena1_attn_head;                // 1 contiguous allocation for attn + unembed
  DeviceArena arena2_small_embed;              // 1 contiguous allocation for embed + small FP32

  bool quant_embed = false;
  int embed_k = 0;
  int embed_groups = 0;
  const uint16_t* embed_trellis = nullptr;  // [vocab, groups * (1 + 16*K)]
  const float* embed_signs = nullptr;       // [groups * 256]
  const float* dense_embed = nullptr;       // [vocab, D]

  const float* embed_norm = nullptr;
  const float* final_norm = nullptr;
  const float* output_query = nullptr;
  const float* message_query = nullptr;
  Inkling2LinearRef unembed;
  std::vector<DeviceLayerWeights> layers;

  size_t AllocationCount() const noexcept {
    return arena0_moe_layers.size() + (arena1_attn_head.base ? 1 : 0) + (arena2_small_embed.base ? 1 : 0);
  }
};

inline Inkling2LinearRef UploadExl3LinearToArena(DeviceArena& arena, const uint8_t* trellis_bytes,
                                                 const uint16_t* suh_f16, const uint16_t* svh_f16, int in_dim,
                                                 int out_dim, int k) {
  if (!trellis_bytes || !suh_f16 || !svh_f16) {
    throw std::invalid_argument("inkling2: null EXL3 linear buffer pointer");
  }
  if (!crucible::LoadableDecodeK(k) || in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0) {
    throw std::invalid_argument("inkling2: invalid EXL3 linear dimensions or K");
  }
  const size_t tiles_dwords = CheckedMul3(size_t(in_dim / 16), size_t(out_dim / 16), size_t(8 * k));
  std::vector<uint32_t> repacked(tiles_dwords);
  RepackExl3TrellisToCrucible(trellis_bytes, in_dim, out_dim, k, repacked.data());

  Inkling2LinearRef ref;
  ref.in_dim = in_dim;
  ref.out_dim = out_dim;
  ref.k = k;
  ref.tiles = arena.UploadVector(repacked);
  ref.suh = reinterpret_cast<const __half*>(arena.UploadRaw(suh_f16, CheckedMulBytes(size_t(in_dim), sizeof(uint16_t))));
  ref.svh = reinterpret_cast<const __half*>(arena.UploadRaw(svh_f16, CheckedMulBytes(size_t(out_dim), sizeof(uint16_t))));
  return ref;
}

inline void RequireVecSize(const std::vector<float>& v, size_t expected, const char* name) {
  if (v.size() != expected) {
    throw std::invalid_argument(std::string("inkling2: host weight size mismatch for ") + name);
  }
}

inline Inkling2DeviceWeights UploadFloatWeights(const Inkling2Weights& w, const PackSummary& pack,
                                               const Inkling2ArenaPlan& plan, st::Checkpoint* ck = nullptr) {
  const auto& g = w.geom;
  if (!g.IsValid()) throw std::invalid_argument("inkling2: invalid geometry for GPU upload");
  if (w.layers.size() != size_t(g.layers)) {
    throw std::invalid_argument("inkling2: host layers count mismatch");
  }

  const size_t d = size_t(g.hidden);
  const size_t q_dim = CheckedDimProd(g.q_heads, g.head_dim);
  const size_t kv_dim = CheckedDimProd(g.kv_heads, g.head_dim);
  const size_t r_dim = CheckedDimProd(g.q_heads, g.d_rel);
  const size_t sck = size_t(g.sconv_kernel);
  const size_t two_inter = CheckedMulBytes(2, size_t(g.moe_inter));

  // Validate all host tensor sizes and layer flags before allocating any GPU memory.
  if (!pack.quantized_embed) RequireVecSize(w.embed, CheckedMulBytes(size_t(g.vocab), d), "embed");
  RequireVecSize(w.embed_norm, d, "embed_norm");
  RequireVecSize(w.final_norm, d, "final_norm");
  RequireVecSize(w.output_query, d, "output_query");
  if (!pack.unembed_k && !pack.bf16_head) RequireVecSize(w.unembed, CheckedMulBytes(size_t(g.unpadded_vocab), d), "unembed");
  if (g.loop_passes > 1) {
    RequireVecSize(w.message_query, CheckedMul3(size_t(g.LoopLen()), 4, d), "message_query");
  }
  for (int l = 0; l < g.layers; ++l) {
    const LayerWeights& src = w.layers[size_t(l)];
    if (src.is_full != g.IsFullAttn(l) || src.is_loop != g.IsLoopLayer(l)) {
      throw std::invalid_argument("inkling2: layer is_full/is_loop flag does not match geometry");
    }
    const size_t rel_ext = size_t(src.is_full ? g.rel_extent : g.sliding_window);
    RequireVecSize(src.mlp_query, d, "mlp_query");
    if (l > 0) RequireVecSize(src.attn_query, src.is_full ? CheckedMulBytes(3, d) : d, "attn_query");
    if (src.is_full) {
      RequireVecSize(src.q_input_norm, d, "q_input_norm");
      RequireVecSize(src.k_input_norm, d, "k_input_norm");
      RequireVecSize(src.v_input_norm, d, "v_input_norm");
      RequireVecSize(src.k_sconv_w, CheckedMulBytes(sck, kv_dim), "k_sconv_w");
      RequireVecSize(src.k_sconv_dyn, CheckedMul3(size_t(g.kv_heads), sck, d), "k_sconv_dyn");
      RequireVecSize(src.v_sconv_w, CheckedMulBytes(sck, kv_dim), "v_sconv_w");
      RequireVecSize(src.v_sconv_dyn, CheckedMul3(size_t(g.kv_heads), sck, d), "v_sconv_dyn");
    } else {
      RequireVecSize(src.input_norm, d, "input_norm");
      RequireVecSize(src.k_sconv_w, CheckedMulBytes(kv_dim, sck), "k_sconv_w");
      RequireVecSize(src.v_sconv_w, CheckedMulBytes(kv_dim, sck), "v_sconv_w");
    }
    RequireVecSize(src.mlp_norm, d, "mlp_norm");
    if (!pack.Exl3Attention()) {
      RequireVecSize(src.wq, CheckedMulBytes(q_dim, d), "wq");
      RequireVecSize(src.wk, CheckedMulBytes(kv_dim, d), "wk");
      RequireVecSize(src.wv, CheckedMulBytes(kv_dim, d), "wv");
      RequireVecSize(src.wo, CheckedMulBytes(d, q_dim), "wo");
      RequireVecSize(src.gate_attn, CheckedMulBytes(q_dim, d), "gate_attn");
      RequireVecSize(src.wr, CheckedMulBytes(r_dim, d), "wr");
    }
    RequireVecSize(src.sink_proj, CheckedMulBytes(size_t(g.q_heads), d), "sink_proj");
    RequireVecSize(src.q_clip_s, q_dim, "q_clip_s");
    RequireVecSize(src.rel_clip_s, r_dim, "rel_clip_s");
    RequireVecSize(src.rel_proj, CheckedMulBytes(size_t(g.d_rel), rel_ext), "rel_proj");
    RequireVecSize(src.post_attn_conv, CheckedMulBytes(d, sck), "post_attn_conv");
    RequireVecSize(src.post_mlp_conv, CheckedMulBytes(d, sck), "post_mlp_conv");
    RequireVecSize(src.router_w, CheckedMulBytes(size_t(g.n_experts), d), "router_w");
    RequireVecSize(src.router_bias, size_t(g.n_experts), "router_bias");
    if (pack.format == PackFormat::kDenseBf16) {
      RequireVecSize(src.gate_up, CheckedMul3(size_t(g.n_experts), two_inter, d), "gate_up");
      RequireVecSize(src.down, CheckedMul3(size_t(g.n_experts), d, size_t(g.moe_inter)), "down");
    }
    if (src.is_loop) {
      const size_t r = size_t(g.loop_gate_rank);
      auto check_ctrl = [&](const MessageGateWeights& m) {
        RequireVecSize(m.down, CheckedMul3(r, 2, d), "ctrl.down");
        RequireVecSize(m.gain, CheckedMulBytes(d, r), "ctrl.gain");
        RequireVecSize(m.forget, CheckedMulBytes(d, r), "ctrl.forget");
      };
      check_ctrl(src.ctrl_q);
      check_ctrl(src.ctrl_k);
      check_ctrl(src.ctrl_v);
      check_ctrl(src.ctrl_mlp);
    }
  }


  Inkling2DeviceWeights dw;
  dw.geom = g;
  dw.arena0_moe_layers.reserve(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    dw.arena0_moe_layers.emplace_back(plan.arena0_moe_layers[size_t(l)]);
  }
  dw.arena1_attn_head = DeviceArena(plan.arena1_attn_head);
  dw.arena2_small_embed = DeviceArena(plan.arena2_small_embed);

  dw.quant_embed = false;
  dw.dense_embed = dw.arena2_small_embed.UploadVector(w.embed);
  dw.embed_norm = dw.arena2_small_embed.UploadVector(w.embed_norm);
  dw.final_norm = dw.arena2_small_embed.UploadVector(w.final_norm);
  dw.output_query = dw.arena2_small_embed.UploadVector(w.output_query);
  if (g.loop_passes > 1) {
    dw.message_query = dw.arena2_small_embed.UploadVector(w.message_query);
  }

  dw.layers.resize(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    const LayerWeights& src = w.layers[size_t(l)];
    DeviceLayerWeights& dst = dw.layers[size_t(l)];
    dst.is_full = src.is_full;
    dst.is_loop = src.is_loop;

    dst.mlp_query = dw.arena2_small_embed.UploadVector(src.mlp_query);
    if (l > 0) dst.attn_query = dw.arena2_small_embed.UploadVector(src.attn_query);
    if (src.is_full) {
      dst.q_input_norm = dw.arena2_small_embed.UploadVector(src.q_input_norm);
      dst.k_input_norm = dw.arena2_small_embed.UploadVector(src.k_input_norm);
      dst.v_input_norm = dw.arena2_small_embed.UploadVector(src.v_input_norm);
      dst.k_sconv_w = dw.arena2_small_embed.UploadVector(src.k_sconv_w);
      dst.k_sconv_dyn = dw.arena2_small_embed.UploadVector(src.k_sconv_dyn);
      dst.v_sconv_w = dw.arena2_small_embed.UploadVector(src.v_sconv_w);
      dst.v_sconv_dyn = dw.arena2_small_embed.UploadVector(src.v_sconv_dyn);
    } else {
      dst.input_norm = dw.arena2_small_embed.UploadVector(src.input_norm);
      dst.k_sconv_w = dw.arena2_small_embed.UploadVector(src.k_sconv_w);
      dst.v_sconv_w = dw.arena2_small_embed.UploadVector(src.v_sconv_w);
    }
    dst.mlp_norm = dw.arena2_small_embed.UploadVector(src.mlp_norm);
    dst.sink_proj = dw.arena2_small_embed.UploadVector(src.sink_proj);
    dst.q_clip_s = dw.arena2_small_embed.UploadVector(src.q_clip_s);
    dst.rel_clip_s = dw.arena2_small_embed.UploadVector(src.rel_clip_s);
    dst.rel_proj = dw.arena2_small_embed.UploadVector(src.rel_proj);
    dst.post_attn_conv = dw.arena2_small_embed.UploadVector(src.post_attn_conv);
    dst.post_mlp_conv = dw.arena2_small_embed.UploadVector(src.post_mlp_conv);
    const std::string prefix = "model.llm.layers." + std::to_string(l) + ".";
    auto& arena = dw.arena2_small_embed;
    dst.router_w = UploadPrepMatrix(arena, ck, prefix + "mlp.gate.weight", src.router_w);
    dst.router_bias = arena.UploadVector(src.router_bias);
    if (src.is_loop) {
      auto upload_ctrl = [&](const char* tag, const MessageGateWeights& m, DeviceMessageGate& dm) {
        const auto cp = prefix + "controllers." + tag + ".";
        dm.down = UploadPrepMatrix(arena, ck, cp + "down_weight", m.down);
        dm.gain = UploadPrepMatrix(arena, ck, cp + "gain_weight", m.gain, g.loop_gate_rank);
        dm.forget = UploadPrepMatrix(arena, ck, cp + "forget_weight", m.forget, g.loop_gate_rank);
      };
      upload_ctrl("attn", src.ctrl_q, dst.ctrl_q);
      upload_ctrl("k", src.ctrl_k, dst.ctrl_k);
      upload_ctrl("v", src.ctrl_v, dst.ctrl_v);
      upload_ctrl("mlp", src.ctrl_mlp, dst.ctrl_mlp);
    }

    if (!pack.Exl3Attention()) {
      auto projection = [&](const char* key, const std::vector<float>& v, int in, int out) {
        return UploadDenseLinear(dw.arena1_attn_head, ck, prefix + "attn." + key + ".weight", v, in, out);
      };
      dst.wq = projection("wq_du", src.wq, g.hidden, int(q_dim));
      dst.wk = projection("wk_dv", src.wk, g.hidden, int(kv_dim));
      dst.wv = projection("wv_dv", src.wv, g.hidden, int(kv_dim));
      dst.wo = projection("wo_ud", src.wo, int(q_dim), g.hidden);
      dst.gate_attn = projection("gate_attn", src.gate_attn, g.hidden, int(q_dim));
      dst.wr = projection("wr_du", src.wr, g.hidden, int(r_dim));
    }

    dst.dense_gate_up = dw.arena0_moe_layers[size_t(l)].UploadVector(src.gate_up);
    dst.dense_down = dw.arena0_moe_layers[size_t(l)].UploadVector(src.down);
  }
  if (!pack.unembed_k && !pack.bf16_head) {
    dw.unembed = UploadDenseLinear(dw.arena1_attn_head, nullptr, "", w.unembed, g.hidden, g.unpadded_vocab);
  }
  return dw;
}

inline Inkling2DeviceWeights UploadInkling2DenseWeights(const Inkling2Weights& w) {
  return UploadFloatWeights(w, PackSummary{}, PlanInkling2DenseArenas(w.geom));
}

}  // namespace crucible::inkling2
