// HIP device weights, KV state, workspace, dense uploader, and speculative rollback buffer
// for the Inkling 2 Mini DSpark MTP drafter. Pure host+HIP-runtime types (zero __global__ kernels),
// so engine/ffi/inkling2_ffi.hip can link cleanly against gpu_kernels_tu.hip with zero duplicate symbols.
#pragma once

#include "../../gfx1151/common.h"
#include "arena_plan.h"
#include "gpu_arena.h"
#include "gpu_state.h"
#include "mtp_geometry.h"
#include "mtp_pack.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::inkling2 {

inline constexpr int kMaxMtpTaps = 16;
inline constexpr int kMaxMtpHeadDim = 128;  // Matches kMaxHeadDim enforced in WarmMtpContextGpu/ProposeMtpBlockGpu.
inline constexpr int kMtpAttnSplits = 8;

struct DeviceMtpLayerWeights {
  bool is_local = false;
  const float* input_layernorm = nullptr;           // [D]
  const float* dflare_norm = nullptr;               // [D]
  const float* post_attention_layernorm = nullptr;  // [D]
  const float* q_norm = nullptr;                    // [head_dim]
  const float* k_norm = nullptr;                    // [head_dim]
  const float* k_norm_ctx = nullptr;                // [head_dim]

  Inkling2LinearRef q_proj;      // [q_dim, D]
  Inkling2LinearRef k_proj;      // [kv_dim, D]
  Inkling2LinearRef v_proj;      // [kv_dim, D]
  Inkling2LinearRef o_proj;      // [D, q_dim]
  Inkling2LinearRef k_proj_ctx;  // [kv_dim, D]
  Inkling2LinearRef v_proj_ctx;  // [kv_dim, D]
  Inkling2LinearRef gate_proj;   // [inter, D]
  Inkling2LinearRef up_proj;     // [inter, D]
  Inkling2LinearRef down_proj;   // [D, inter]
};

struct Inkling2MtpDeviceWeights {
  Inkling2MtpGeometry geom;
  DeviceArena arena;  // Single 256B-aligned contiguous device buffer for all MTP weights.

  const float* fuse_weight = nullptr;         // [layers + 1, num_taps]
  const float* mask_embed = nullptr;          // [D]
  const float* final_norm = nullptr;          // [D]
  const float* markov_dflare_norm = nullptr;  // [D]
  const float* markov_w1 = nullptr;           // [vocab, markov_rank]
  const float* rnn_proj_w = nullptr;          // [3 * markov_rank, 2 * markov_rank + 2 * D]
  const float* rnn_proj_b = nullptr;          // [3 * markov_rank]
  const float* hidden_out_w = nullptr;        // [D, markov_rank]
  const float* hidden_out_b = nullptr;        // [D]
  std::vector<DeviceMtpLayerWeights> layers;
};

struct Inkling2MtpDeviceState {
  Inkling2MtpGeometry geom;
  int max_ctx = 0;
  int pos = 0;

  DeviceArena pool_arena;
  size_t pool_bytes = 0;
  std::vector<DeviceKvSlot> kv;  // [layers]
  float* f_rnn = nullptr;        // [D]

  Inkling2MtpDeviceState(const Inkling2MtpGeometry& g, int max_context)
      : geom(g), max_ctx(max_context), pos(0) {
    if (!g.IsValid()) throw std::invalid_argument("inkling2 mtp gpu state: invalid geometry");
    if (max_context <= 0 || max_context > g.max_context) {
      throw std::invalid_argument("inkling2 mtp gpu state: max_context out of range");
    }
    const size_t kv_dim = CheckedDimProd(g.kv_heads, g.head_dim);
    const size_t d = size_t(g.hidden);

    kv.resize(size_t(g.layers));
    std::vector<size_t> k_off(size_t(g.layers));
    std::vector<size_t> v_off(size_t(g.layers));
    size_t total_elems = 0;
    for (int l = 0; l < g.layers; ++l) {
      const bool local = g.IsLocalLayer(l);
      const int cap = local ? std::min(max_context, g.sliding_window) : max_context;
      const size_t slot_elems = CheckedMulBytes(size_t(cap), kv_dim);
      kv[size_t(l)].is_sliding = local;
      kv[size_t(l)].capacity = cap;
      k_off[size_t(l)] = total_elems;
      total_elems = CheckedAddBytes(total_elems, slot_elems);
      v_off[size_t(l)] = total_elems;
      total_elems = CheckedAddBytes(total_elems, slot_elems);
    }
    const size_t f_rnn_off = total_elems;
    total_elems = CheckedAddBytes(total_elems, d);
    pool_bytes = Align256(CheckedMulBytes(total_elems, sizeof(float)));
    pool_arena = DeviceArena(pool_bytes);
    float* base = reinterpret_cast<float*>(pool_arena.base);
    for (int l = 0; l < g.layers; ++l) {
      kv[size_t(l)].k = base + k_off[size_t(l)];
      kv[size_t(l)].v = base + v_off[size_t(l)];
    }
    f_rnn = base + f_rnn_off;
    Reset();
  }

  Inkling2MtpDeviceState(const Inkling2MtpDeviceState&) = delete;
  Inkling2MtpDeviceState& operator=(const Inkling2MtpDeviceState&) = delete;

  void Reset(hipStream_t stream = nullptr) {
    pos = 0;
    if (pool_bytes > 0 && pool_arena.base) {
      HIP_OK(hipMemsetAsync(pool_arena.base, 0, pool_bytes, stream));
    }
  }
};

struct Inkling2MtpDeviceWorkspace {
  Inkling2MtpGeometry geom;
  int max_warm_tokens = 0;
  int max_unembed_stride = 0;

  DeviceArena pool_arena;
  size_t pool_bytes = 0;

  // WarmMtpContextGpu buffers (sized for max_warm_tokens)
  float* taps = nullptr;    // [max_warm_tokens, num_taps, D]
  float* warm_c = nullptr;  // [max_warm_tokens, D]
  float* warm_k = nullptr;  // [max_warm_tokens, kv_dim]
  float* warm_v = nullptr;  // [max_warm_tokens, kv_dim]

  // ProposeMtpBlockGpu buffers (sized for b = block_size)
  float* x_cur = nullptr;     // [b, D]
  float* h_norm = nullptr;    // [b, D]
  float* q_blk = nullptr;     // [b, q_dim]
  float* k_self = nullptr;    // [b, kv_dim]
  float* v_self = nullptr;    // [b, kv_dim]
  float* attn_out = nullptr;       // [b, q_dim]
  float* attn_partials = nullptr;  // [b, q_heads, kMtpAttnSplits, head_dim + 2]
  float* o_proj = nullptr;    // [b, D]
  float* gate = nullptr;      // [b, inter]
  float* up = nullptr;        // [b, inter]
  float* act = nullptr;       // [b, inter]
  float* h_blk = nullptr;     // [b, D]

  // Sequential Markov RNN head buffers
  float* rnn_state = nullptr;   // [markov_rank]
  float* rnn_in = nullptr;      // [2 * markov_rank + 2 * D]
  float* rnn_joint = nullptr;   // [3 * markov_rank]
  float* rnn_latent = nullptr;  // [markov_rank]
  float* h_delta = nullptr;     // [D]
  float* h_eff = nullptr;       // [D]
  float* logits = nullptr;      // [max_unembed_stride]
  int* draft_tok = nullptr;     // [block_size], anchor followed by draft IDs

  Inkling2MtpDeviceWorkspace(const Inkling2MtpGeometry& g, int max_warm_tok = 64, int unembed_stride = 0)
      : geom(g), max_warm_tokens(max_warm_tok) {
    if (!g.IsValid()) throw std::invalid_argument("inkling2 mtp gpu workspace: invalid geometry");
    if (max_warm_tok <= 0) throw std::invalid_argument("inkling2 mtp gpu workspace: max_warm_tokens must be positive");
    if (unembed_stride < 0) {
      throw std::invalid_argument("inkling2 mtp gpu workspace: unembed_stride must be nonnegative");
    }
    const size_t vocab_max = size_t(std::max(g.vocab, g.unpadded_vocab));
    const size_t min_stride = std::max(vocab_max, CheckedAlignUp(vocab_max, 128));
    const int min_stride_i = CheckedIntSize(min_stride);
    max_unembed_stride = unembed_stride > 0 ? std::max(unembed_stride, min_stride_i) : min_stride_i;

    const size_t w = size_t(max_warm_tok);
    const size_t b = size_t(g.block_size);
    const size_t d = size_t(g.hidden);
    const size_t q_dim = CheckedDimProd(g.q_heads, g.head_dim);
    const size_t kv_dim = CheckedDimProd(g.kv_heads, g.head_dim);
    const size_t inter = size_t(g.intermediate);
    const size_t r = size_t(g.markov_rank);

    size_t total = 0;
    auto add = [&](size_t bytes) { total = CheckedAddBytes(total, Align256(bytes)); };

    add(CheckedMul4(w, size_t(g.num_taps), d, sizeof(float)));
    add(CheckedMul3(w, d, sizeof(float)));
    add(CheckedMul3(w, kv_dim, sizeof(float)));
    add(CheckedMul3(w, kv_dim, sizeof(float)));

    add(CheckedMul3(b, d, sizeof(float)));
    add(CheckedMul3(b, d, sizeof(float)));
    add(CheckedMul3(b, q_dim, sizeof(float)));
    add(CheckedMul3(b, kv_dim, sizeof(float)));
    add(CheckedMul3(b, kv_dim, sizeof(float)));
    const size_t attn_part_bytes =
        CheckedMul4(size_t(kMtpAttnSplits), b, size_t(g.q_heads), CheckedMulBytes(size_t(g.head_dim + 2), sizeof(float)));
    add(CheckedMul3(b, q_dim, sizeof(float)));
    add(attn_part_bytes);
    add(CheckedMul3(b, d, sizeof(float)));
    add(CheckedMul3(b, inter, sizeof(float)));
    add(CheckedMul3(b, inter, sizeof(float)));
    add(CheckedMul3(b, inter, sizeof(float)));
    add(CheckedMul3(b, d, sizeof(float)));

    add(CheckedMulBytes(r, sizeof(float)));
    add(CheckedMulBytes(size_t(g.RnnProjInDim()), sizeof(float)));
    add(CheckedMulBytes(size_t(g.RnnProjOutDim()), sizeof(float)));
    add(CheckedMulBytes(r, sizeof(float)));
    add(CheckedMulBytes(d, sizeof(float)));
    add(CheckedMulBytes(d, sizeof(float)));
    add(CheckedMulBytes(size_t(max_unembed_stride), sizeof(float)));
    add(CheckedMulBytes(b, sizeof(int)));

    pool_bytes = total;
    pool_arena = DeviceArena(pool_bytes);
    auto alloc = [&](size_t bytes) { return pool_arena.AllocBytes(bytes); };

    taps = reinterpret_cast<float*>(alloc(CheckedMul4(w, size_t(g.num_taps), d, sizeof(float))));
    warm_c = reinterpret_cast<float*>(alloc(CheckedMul3(w, d, sizeof(float))));
    warm_k = reinterpret_cast<float*>(alloc(CheckedMul3(w, kv_dim, sizeof(float))));
    warm_v = reinterpret_cast<float*>(alloc(CheckedMul3(w, kv_dim, sizeof(float))));

    x_cur = reinterpret_cast<float*>(alloc(CheckedMul3(b, d, sizeof(float))));
    h_norm = reinterpret_cast<float*>(alloc(CheckedMul3(b, d, sizeof(float))));
    q_blk = reinterpret_cast<float*>(alloc(CheckedMul3(b, q_dim, sizeof(float))));
    k_self = reinterpret_cast<float*>(alloc(CheckedMul3(b, kv_dim, sizeof(float))));
    v_self = reinterpret_cast<float*>(alloc(CheckedMul3(b, kv_dim, sizeof(float))));
    attn_out = reinterpret_cast<float*>(alloc(CheckedMul3(b, q_dim, sizeof(float))));
    attn_partials = reinterpret_cast<float*>(alloc(attn_part_bytes));
    o_proj = reinterpret_cast<float*>(alloc(CheckedMul3(b, d, sizeof(float))));
    gate = reinterpret_cast<float*>(alloc(CheckedMul3(b, inter, sizeof(float))));
    up = reinterpret_cast<float*>(alloc(CheckedMul3(b, inter, sizeof(float))));
    act = reinterpret_cast<float*>(alloc(CheckedMul3(b, inter, sizeof(float))));
    h_blk = reinterpret_cast<float*>(alloc(CheckedMul3(b, d, sizeof(float))));

    rnn_state = reinterpret_cast<float*>(alloc(CheckedMulBytes(r, sizeof(float))));
    rnn_in = reinterpret_cast<float*>(alloc(CheckedMulBytes(size_t(g.RnnProjInDim()), sizeof(float))));
    rnn_joint = reinterpret_cast<float*>(alloc(CheckedMulBytes(size_t(g.RnnProjOutDim()), sizeof(float))));
    rnn_latent = reinterpret_cast<float*>(alloc(CheckedMulBytes(r, sizeof(float))));
    h_delta = reinterpret_cast<float*>(alloc(CheckedMulBytes(d, sizeof(float))));
    h_eff = reinterpret_cast<float*>(alloc(CheckedMulBytes(d, sizeof(float))));
    logits = reinterpret_cast<float*>(alloc(CheckedMulBytes(size_t(max_unembed_stride), sizeof(float))));
    draft_tok = reinterpret_cast<int*>(alloc(CheckedMulBytes(b, sizeof(int))));
  }

  Inkling2MtpDeviceWorkspace(const Inkling2MtpDeviceWorkspace&) = delete;
  Inkling2MtpDeviceWorkspace& operator=(const Inkling2MtpDeviceWorkspace&) = delete;
};

// Validates and uploads host FP32 DSpark MTP weights into a single 256B-aligned DeviceArena.
inline Inkling2MtpDeviceWeights UploadMtpFloatWeights(const Inkling2MtpWeights& w, size_t packed_bytes,
                                                     st::Checkpoint* ck = nullptr) {
  const auto& g = w.geom;
  if (!g.IsValid()) throw std::invalid_argument("inkling2 mtp gpu upload: invalid geometry");
  if (g.num_taps > kMaxMtpTaps || g.head_dim > kMaxMtpHeadDim) {
    throw std::invalid_argument("inkling2 mtp gpu upload: num_taps or head_dim exceeds GPU kernel limits");
  }
  if (w.layers.size() != size_t(g.layers)) {
    throw std::invalid_argument("inkling2 mtp gpu upload: layer count mismatch");
  }

  const size_t d = size_t(g.hidden);
  const size_t q_dim = CheckedDimProd(g.q_heads, g.head_dim);
  const size_t kv_dim = CheckedDimProd(g.kv_heads, g.head_dim);
  const size_t inter = size_t(g.intermediate);
  const size_t r = size_t(g.markov_rank);

  RequireVecSize(w.fuse_weight, CheckedMulBytes(size_t(g.layers + 1), size_t(g.num_taps)), "mtp.fuse_weight");
  RequireVecSize(w.mask_embed, d, "mtp.mask_embed");
  RequireVecSize(w.final_norm, d, "mtp.final_norm");
  RequireVecSize(w.markov_dflare_norm, d, "mtp.markov_dflare_norm");
  RequireVecSize(w.markov_w1, CheckedMulBytes(size_t(g.vocab), r), "mtp.markov_w1");
  RequireVecSize(w.rnn_proj_w, CheckedMulBytes(size_t(g.RnnProjOutDim()), size_t(g.RnnProjInDim())), "mtp.rnn_proj_w");
  RequireVecSize(w.rnn_proj_b, size_t(g.RnnProjOutDim()), "mtp.rnn_proj_b");
  RequireVecSize(w.hidden_out_w, CheckedMulBytes(d, r), "mtp.hidden_out_w");
  RequireVecSize(w.hidden_out_b, d, "mtp.hidden_out_b");

  size_t total = packed_bytes;
  auto add_vec = [&](const std::vector<float>& v) {
    total = CheckedAddBytes(total, Align256(CheckedMulBytes(v.size(), sizeof(float))));
  };
  add_vec(w.fuse_weight);
  add_vec(w.mask_embed);
  add_vec(w.final_norm);
  add_vec(w.markov_dflare_norm);
  add_vec(w.markov_w1);
  add_vec(w.rnn_proj_w);
  add_vec(w.rnn_proj_b);
  add_vec(w.hidden_out_w);
  add_vec(w.hidden_out_b);

  for (int l = 0; l < g.layers; ++l) {
    const auto& lw = w.layers[size_t(l)];
    RequireVecSize(lw.input_layernorm, d, "mtp.layer.input_layernorm");
    RequireVecSize(lw.dflare_norm, d, "mtp.layer.dflare_norm");
    RequireVecSize(lw.post_attention_layernorm, d, "mtp.layer.post_attention_layernorm");
    RequireVecSize(lw.q_norm, size_t(g.head_dim), "mtp.layer.q_norm");
    RequireVecSize(lw.k_norm, size_t(g.head_dim), "mtp.layer.k_norm");
    RequireVecSize(lw.k_norm_ctx, size_t(g.head_dim), "mtp.layer.k_norm_ctx");

    add_vec(lw.input_layernorm);
    add_vec(lw.dflare_norm);
    add_vec(lw.post_attention_layernorm);
    add_vec(lw.q_norm);
    add_vec(lw.k_norm);
    add_vec(lw.k_norm_ctx);
    if (packed_bytes) continue;
    RequireVecSize(lw.q_proj, CheckedMulBytes(q_dim, d), "mtp.layer.q_proj");
    RequireVecSize(lw.k_proj, CheckedMulBytes(kv_dim, d), "mtp.layer.k_proj");
    RequireVecSize(lw.v_proj, CheckedMulBytes(kv_dim, d), "mtp.layer.v_proj");
    RequireVecSize(lw.o_proj, CheckedMulBytes(d, q_dim), "mtp.layer.o_proj");
    RequireVecSize(lw.k_proj_ctx, CheckedMulBytes(kv_dim, d), "mtp.layer.k_proj_ctx");
    RequireVecSize(lw.v_proj_ctx, CheckedMulBytes(kv_dim, d), "mtp.layer.v_proj_ctx");
    RequireVecSize(lw.gate_proj, CheckedMulBytes(inter, d), "mtp.layer.gate_proj");
    RequireVecSize(lw.up_proj, CheckedMulBytes(inter, d), "mtp.layer.up_proj");
    RequireVecSize(lw.down_proj, CheckedMulBytes(d, inter), "mtp.layer.down_proj");
    const std::string prefix = "layers." + std::to_string(l) + ".";
    auto add_matrix = [&](const char* name, const std::vector<float>& v) {
      const auto type = ck ? PrepDtype(ck->Info(prefix + name).dtype) : PrepType::kF32;
      total = CheckedAddBytes(total, Align256(CheckedMulBytes(v.size(), PrepBytes(type))));
    };
    add_matrix("self_attn.q_proj.weight", lw.q_proj);
    add_matrix("self_attn.k_proj.weight", lw.k_proj);
    add_matrix("self_attn.v_proj.weight", lw.v_proj);
    add_matrix("self_attn.o_proj.weight", lw.o_proj);
    add_matrix("self_attn.k_proj_ctx.weight", lw.k_proj_ctx);
    add_matrix("self_attn.v_proj_ctx.weight", lw.v_proj_ctx);
    add_matrix("mlp.gate_proj.weight", lw.gate_proj);
    add_matrix("mlp.up_proj.weight", lw.up_proj);
    add_matrix("mlp.down_proj.weight", lw.down_proj);
  }

  Inkling2MtpDeviceWeights dw;
  dw.geom = g;
  dw.arena = DeviceArena(total);

  dw.fuse_weight = dw.arena.UploadVector(w.fuse_weight);
  dw.mask_embed = dw.arena.UploadVector(w.mask_embed);
  dw.final_norm = dw.arena.UploadVector(w.final_norm);
  dw.markov_dflare_norm = dw.arena.UploadVector(w.markov_dflare_norm);
  dw.markov_w1 = dw.arena.UploadVector(w.markov_w1);
  dw.rnn_proj_w = dw.arena.UploadVector(w.rnn_proj_w);
  dw.rnn_proj_b = dw.arena.UploadVector(w.rnn_proj_b);
  dw.hidden_out_w = dw.arena.UploadVector(w.hidden_out_w);
  dw.hidden_out_b = dw.arena.UploadVector(w.hidden_out_b);

  dw.layers.resize(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    const auto& src = w.layers[size_t(l)];
    auto& dst = dw.layers[size_t(l)];
    dst.is_local = g.IsLocalLayer(l);
    dst.input_layernorm = dw.arena.UploadVector(src.input_layernorm);
    dst.dflare_norm = dw.arena.UploadVector(src.dflare_norm);
    dst.post_attention_layernorm = dw.arena.UploadVector(src.post_attention_layernorm);
    dst.q_norm = dw.arena.UploadVector(src.q_norm);
    dst.k_norm = dw.arena.UploadVector(src.k_norm);
    dst.k_norm_ctx = dw.arena.UploadVector(src.k_norm_ctx);
    if (packed_bytes) continue;
    const std::string prefix = "layers." + std::to_string(l) + ".";
    auto upload_lin = [&](const char* name, const std::vector<float>& v, int in, int out) {
      return UploadDenseLinear(dw.arena, ck, prefix + name, v, in, out);
    };
    dst.q_proj = upload_lin("self_attn.q_proj.weight", src.q_proj, g.hidden, int(q_dim));
    dst.k_proj = upload_lin("self_attn.k_proj.weight", src.k_proj, g.hidden, int(kv_dim));
    dst.v_proj = upload_lin("self_attn.v_proj.weight", src.v_proj, g.hidden, int(kv_dim));
    dst.o_proj = upload_lin("self_attn.o_proj.weight", src.o_proj, int(q_dim), g.hidden);
    dst.k_proj_ctx = upload_lin("self_attn.k_proj_ctx.weight", src.k_proj_ctx, g.hidden, int(kv_dim));
    dst.v_proj_ctx = upload_lin("self_attn.v_proj_ctx.weight", src.v_proj_ctx, g.hidden, int(kv_dim));
    dst.gate_proj = upload_lin("mlp.gate_proj.weight", src.gate_proj, g.hidden, g.intermediate);
    dst.up_proj = upload_lin("mlp.up_proj.weight", src.up_proj, g.hidden, g.intermediate);
    dst.down_proj = upload_lin("mlp.down_proj.weight", src.down_proj, g.intermediate, g.hidden);
  }
  return dw;
}

inline Inkling2MtpDeviceWeights UploadInkling2MtpDenseWeights(const Inkling2MtpWeights& w) {
  return UploadMtpFloatWeights(w, 0);
}

// Single-launch 128-bit vectorized strided 2D copy (replaces hipMemcpy2DAsync's N separate copyBuffer dispatches).
// Function template gives standard ODR-safe weak/COMDAT linkage across multiple HIP translation units.
template <int = 0>
__global__ void __launch_bounds__(256) InklingCopyStrided2DKernel(
    uint8_t* __restrict__ dst, size_t dst_pitch, const uint8_t* __restrict__ src, size_t src_pitch,
    size_t width_bytes, int n_slices) {
  const int m = blockIdx.x;
  if (m >= n_slices) return;
  const size_t n16 = width_bytes >> 4;
  uint4* d4 = reinterpret_cast<uint4*>(dst + size_t(m) * dst_pitch);
  const uint4* s4 = reinterpret_cast<const uint4*>(src + size_t(m) * src_pitch);
  for (size_t i = threadIdx.x; i < n16; i += 256) d4[i] = s4[i];
}

// Device rollback buffer for exact GPU speculative verify rollback.
// Saves pre-verify short-conv rings and the <= verify_rows overwritten sliding-window KV slots
// so rejected speculative tokens can be rolled back cleanly without copying full-attention KV.
// The sliding K/V matrices form one pitched array at the start of the KV pool.
// One transfer per contiguous part of the ring replaces a copy for every row
// of every layer. Full-attention history stays in place.
struct Inkling2DeviceRollbackBuffer {
  Inkling2Geometry geom;
  int max_rows;
  KvFormat kv_format;
  const Inkling2DeviceState* source = nullptr;
  int captured_pos0 = 0;
  int captured_rows = 0;
  size_t conv_bytes;
  size_t row_bytes;
  size_t matrices;
  size_t backup_pitch;
  DeviceArena pool_arena;
  uint8_t* conv_backup = nullptr;
  uint8_t* swa_backup = nullptr;

  Inkling2DeviceRollbackBuffer(const Inkling2Geometry& g, int max_verify_rows, KvFormat format = KvFormat::kF32)
      : geom(g), max_rows(max_verify_rows), kv_format(format) {
    if (!g.IsValid() || max_rows <= 0) throw std::invalid_argument("inkling2 gpu rollback: invalid dimensions");
    conv_bytes = PlanInkling2StateBytes(g, std::min(g.max_context, g.sliding_window)).conv_pool_bytes;
    row_bytes = CheckedMul3(g.kv_heads, g.head_dim, KvElemBytes(format));
    matrices = CheckedMulBytes(g.TotalSlidingApps(), 2);
    backup_pitch = CheckedMulBytes(std::min(max_rows, g.sliding_window), row_bytes);
    const auto bytes = CheckedMulBytes(matrices, backup_pitch);
    pool_arena = DeviceArena(CheckedAddBytes(Align256(conv_bytes), Align256(bytes)));
    if (conv_bytes) conv_backup = pool_arena.AllocBytes(conv_bytes);
    if (bytes) swa_backup = pool_arena.AllocBytes(bytes);
  }

  void Capture(const Inkling2DeviceState& st, int rows, hipStream_t stream = nullptr) {
    if (st.geom != geom || rows <= 0 || rows > max_rows || st.conv_pool_bytes != conv_bytes ||
        st.kv_format != kv_format) {
      throw std::invalid_argument("inkling2 gpu rollback: incompatible state or row count");
    }
    if (st.pos < 0 || st.pos > st.max_ctx || rows > st.max_ctx - st.pos) {
      throw std::out_of_range("inkling2 gpu rollback: verification exceeds context");
    }
    source = nullptr;
    captured_pos0 = st.pos;
    captured_rows = rows;
    CopySnapshot(st, false, stream);
    source = &st;
  }

  void RestorePreVerify(Inkling2DeviceState& st, hipStream_t stream = nullptr) {
    if (source != &st || st.pos != captured_pos0 + captured_rows || st.geom != geom ||
        st.kv_format != kv_format) {
      throw std::logic_error("inkling2 gpu rollback: missing, stale or mismatched capture");
    }
    source = nullptr;
    CopySnapshot(st, true, stream);
    st.pos = captured_pos0;
  }

 private:
  void CopySnapshot(const Inkling2DeviceState& st, bool restore, hipStream_t stream) {
    if (conv_bytes) {
      auto* live = st.conv_arena.base;
      HIP_OK(hipMemcpyAsync(restore ? live : conv_backup, restore ? conv_backup : live,
                            conv_bytes, hipMemcpyDeviceToDevice, stream));
    }
    if (!matrices) return;
    const int cap = std::min(st.max_ctx, geom.sliding_window);
    const auto pitch = CheckedMulBytes(cap, row_bytes);
    auto copy = [&](int live_row, int saved_row, int count) {
      if (count <= 0) return;
      auto* live = st.kv_arena.base + live_row * row_bytes;
      auto* saved = swa_backup + saved_row * row_bytes;
      const size_t width_bytes = size_t(count) * row_bytes;
      if ((row_bytes & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(live) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(saved) & 15u) == 0) {
        // Single-launch vectorized 2D copy replaces matrices (~48+) separate __amd_rocclr_copyBuffer dispatches.
        InklingCopyStrided2DKernel<><<<matrices, 256, 0, stream>>>(
            restore ? live : saved, restore ? pitch : backup_pitch,
            restore ? saved : live, restore ? backup_pitch : pitch,
            width_bytes, matrices);
        HIP_OK(hipGetLastError());
      } else {
        HIP_OK(hipMemcpy2DAsync(restore ? live : saved, restore ? pitch : backup_pitch,
                                restore ? saved : live, restore ? backup_pitch : pitch,
                                width_bytes, matrices, hipMemcpyDeviceToDevice, stream));
      }
    };
    const int rows = std::min(captured_rows, cap);
    const int start = captured_pos0 % cap;
    const int first = std::min(rows, cap - start);
    copy(start, 0, first);
    if (first < rows) copy(0, first, rows - first);
  }
};

}  // namespace crucible::inkling2
