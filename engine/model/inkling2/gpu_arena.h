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
      (void)hipFree(base);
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

  bool IsExl3() const noexcept { return k > 0 && tiles != nullptr; }
};

struct DeviceMessageGate {
  const float* down = nullptr;    // [rank, 2*D]
  const float* gain = nullptr;    // [D, rank]
  const float* forget = nullptr;  // [D, rank]
};

struct DeviceExl3Expert {
  Inkling2LinearRef gate;
  Inkling2LinearRef up;
  Inkling2LinearRef down;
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

  const float* router_w = nullptr;     // [E, D]
  const float* router_bias = nullptr;  // [E]

  // Arena 0: either dense [E, 2*I, D] + [E, D, I] or EXL3 per-expert refs.
  const float* dense_gate_up = nullptr;
  const float* dense_down = nullptr;
  std::vector<DeviceExl3Expert> exl3_experts;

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
  if (!crucible::LoadableDecodeK(k) || in_dim <= 0 || out_dim <= 0 || (in_dim % 16) != 0 || (out_dim % 16) != 0) {
    throw std::invalid_argument("inkling2: invalid EXL3 linear dimensions or K");
  }
  const size_t tiles_dwords = CheckedMulBytes(size_t(in_dim / 16) * size_t(out_dim / 16), size_t(8 * k));
  std::vector<uint32_t> repacked(tiles_dwords);
  RepackExl3TrellisToCrucible(trellis_bytes, in_dim, out_dim, k, repacked.data());

  Inkling2LinearRef ref;
  ref.in_dim = in_dim;
  ref.out_dim = out_dim;
  ref.k = k;
  ref.tiles = arena.UploadVector(repacked);
  ref.suh = reinterpret_cast<const __half*>(arena.UploadRaw(suh_f16, size_t(in_dim) * sizeof(uint16_t)));
  ref.svh = reinterpret_cast<const __half*>(arena.UploadRaw(svh_f16, size_t(out_dim) * sizeof(uint16_t)));
  return ref;
}

inline Inkling2DeviceWeights UploadInkling2DenseWeights(const Inkling2Weights& w) {
  const auto& g = w.geom;
  if (!g.IsValid()) throw std::invalid_argument("inkling2: invalid geometry for GPU upload");
  const Inkling2ArenaPlan plan = PlanInkling2DenseArenas(g);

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
  if (!w.message_query.empty()) {
    dw.message_query = dw.arena2_small_embed.UploadVector(w.message_query);
  }

  auto make_dense = [&](DeviceArena& arena, const std::vector<float>& vec, int in_dim, int out_dim) {
    Inkling2LinearRef r;
    r.in_dim = in_dim;
    r.out_dim = out_dim;
    r.k = 0;
    r.dense_w = arena.UploadVector(vec);
    return r;
  };

  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const int r_dim = g.q_heads * g.d_rel;

  dw.layers.resize(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    const LayerWeights& src = w.layers[size_t(l)];
    DeviceLayerWeights& dst = dw.layers[size_t(l)];
    dst.is_full = src.is_full;
    dst.is_loop = src.is_loop;

    // Arena 2: small dense / strict-FP32 tensors.
    dst.mlp_query = dw.arena2_small_embed.UploadVector(src.mlp_query);
    if (!src.attn_query.empty()) dst.attn_query = dw.arena2_small_embed.UploadVector(src.attn_query);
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
    dst.router_w = dw.arena2_small_embed.UploadVector(src.router_w);
    dst.router_bias = dw.arena2_small_embed.UploadVector(src.router_bias);
    if (src.is_loop) {
      auto upload_ctrl = [&](const MessageGateWeights& m, DeviceMessageGate& dm) {
        dm.down = dw.arena2_small_embed.UploadVector(m.down);
        dm.gain = dw.arena2_small_embed.UploadVector(m.gain);
        dm.forget = dw.arena2_small_embed.UploadVector(m.forget);
      };
      upload_ctrl(src.ctrl_q, dst.ctrl_q);
      upload_ctrl(src.ctrl_k, dst.ctrl_k);
      upload_ctrl(src.ctrl_v, dst.ctrl_v);
      upload_ctrl(src.ctrl_mlp, dst.ctrl_mlp);
    }

    // Arena 1: attention linears.
    dst.wq = make_dense(dw.arena1_attn_head, src.wq, g.hidden, q_dim);
    dst.wk = make_dense(dw.arena1_attn_head, src.wk, g.hidden, kv_dim);
    dst.wv = make_dense(dw.arena1_attn_head, src.wv, g.hidden, kv_dim);
    dst.wo = make_dense(dw.arena1_attn_head, src.wo, q_dim, g.hidden);
    dst.gate_attn = make_dense(dw.arena1_attn_head, src.gate_attn, g.hidden, q_dim);
    dst.wr = make_dense(dw.arena1_attn_head, src.wr, g.hidden, r_dim);

    // Arena 0: per-layer MoE experts.
    dst.dense_gate_up = dw.arena0_moe_layers[size_t(l)].UploadVector(src.gate_up);
    dst.dense_down = dw.arena0_moe_layers[size_t(l)].UploadVector(src.down);
  }
  dw.unembed = make_dense(dw.arena1_attn_head, w.unembed, g.hidden, g.unpadded_vocab);
  return dw;
}

}  // namespace crucible::inkling2
