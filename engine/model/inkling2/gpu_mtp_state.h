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
  float* attn_out = nullptr;  // [b, q_dim]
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
    add(CheckedMul3(b, q_dim, sizeof(float)));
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
inline Inkling2MtpDeviceWeights UploadMtpFloatWeights(const Inkling2MtpWeights& w, size_t packed_bytes) {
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
    add_vec(lw.q_proj);
    add_vec(lw.k_proj);
    add_vec(lw.v_proj);
    add_vec(lw.o_proj);
    add_vec(lw.k_proj_ctx);
    add_vec(lw.v_proj_ctx);
    add_vec(lw.gate_proj);
    add_vec(lw.up_proj);
    add_vec(lw.down_proj);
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

  auto upload_lin = [&](const std::vector<float>& vec, int in_dim, int out_dim) {
    Inkling2LinearRef ref;
    ref.in_dim = in_dim;
    ref.out_dim = out_dim;
    ref.k = 0;
    ref.dense_w = dw.arena.UploadVector(vec);
    return ref;
  };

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
    dst.q_proj = upload_lin(src.q_proj, g.hidden, int(q_dim));
    dst.k_proj = upload_lin(src.k_proj, g.hidden, int(kv_dim));
    dst.v_proj = upload_lin(src.v_proj, g.hidden, int(kv_dim));
    dst.o_proj = upload_lin(src.o_proj, int(q_dim), g.hidden);
    dst.k_proj_ctx = upload_lin(src.k_proj_ctx, g.hidden, int(kv_dim));
    dst.v_proj_ctx = upload_lin(src.v_proj_ctx, g.hidden, int(kv_dim));
    dst.gate_proj = upload_lin(src.gate_proj, g.hidden, g.intermediate);
    dst.up_proj = upload_lin(src.up_proj, g.hidden, g.intermediate);
    dst.down_proj = upload_lin(src.down_proj, g.intermediate, g.hidden);
  }
  return dw;
}

inline Inkling2MtpDeviceWeights UploadInkling2MtpDenseWeights(const Inkling2MtpWeights& w) {
  return UploadMtpFloatWeights(w, 0);
}

// Device rollback buffer for exact GPU speculative verify rollback.
// Saves pre-verify short-conv rings and the <= verify_rows overwritten sliding-window KV slots
// so rejected speculative tokens can be rolled back cleanly without copying full-attention KV.
// Uses simple per-slot D2D copies for Phase 4A correctness; Phase 4B can coalesce into a single snapshot kernel.
struct Inkling2DeviceRollbackBuffer {
  Inkling2Geometry geom;
  int max_rows = 0;
  int captured_pos0 = 0;
  int captured_rows = 0;
  size_t conv_bytes = 0;
  size_t kv_dim = 0;
  int swa_slots_per_app = 0;
  std::vector<int> sliding_app_indices;

  DeviceArena pool_arena;
  uint8_t* conv_backup = nullptr;
  float* swa_k_backup = nullptr;
  float* swa_v_backup = nullptr;

  Inkling2DeviceRollbackBuffer(const Inkling2Geometry& g, int max_verify_rows)
      : geom(g), max_rows(max_verify_rows) {
    if (!g.IsValid()) throw std::invalid_argument("inkling2 gpu rollback: invalid geometry");
    if (max_verify_rows <= 0) throw std::invalid_argument("inkling2 gpu rollback: max_verify_rows must be positive");
    const Inkling2StateBytesPlan st_plan = PlanInkling2StateBytes(g, std::max(1, g.sliding_window));
    conv_bytes = st_plan.conv_pool_bytes;
    kv_dim = CheckedDimProd(g.kv_heads, g.head_dim);
    swa_slots_per_app = std::min(max_verify_rows, g.sliding_window);
    for (const AppStep& s : g.BuildSchedule()) {
      if (!s.is_full) sliding_app_indices.push_back(s.cache_slot);
    }
    const size_t swa_elems = CheckedMul3(sliding_app_indices.size(), size_t(swa_slots_per_app), kv_dim);
    const size_t swa_bytes = CheckedMulBytes(swa_elems, sizeof(float));
    const size_t total = CheckedAddBytes(Align256(conv_bytes), CheckedMulBytes(2, Align256(swa_bytes)));
    pool_arena = DeviceArena(total);
    conv_backup = conv_bytes > 0 ? pool_arena.AllocBytes(conv_bytes) : nullptr;
    swa_k_backup = swa_bytes > 0 ? reinterpret_cast<float*>(pool_arena.AllocBytes(swa_bytes)) : nullptr;
    swa_v_backup = swa_bytes > 0 ? reinterpret_cast<float*>(pool_arena.AllocBytes(swa_bytes)) : nullptr;
  }

  Inkling2DeviceRollbackBuffer(const Inkling2DeviceRollbackBuffer&) = delete;
  Inkling2DeviceRollbackBuffer& operator=(const Inkling2DeviceRollbackBuffer&) = delete;

  void Capture(const Inkling2DeviceState& st, int verify_rows, hipStream_t stream = nullptr) {
    if (!(st.geom == geom)) throw std::invalid_argument("inkling2 gpu rollback: state geometry mismatch");
    if (verify_rows <= 0 || verify_rows > max_rows) {
      throw std::invalid_argument("inkling2 gpu rollback: verify_rows out of range");
    }
    if (st.conv_pool_bytes != conv_bytes) {
      throw std::invalid_argument("inkling2 gpu rollback: conv_pool_bytes mismatch");
    }
    captured_pos0 = st.pos;
    captured_rows = verify_rows;
    if (conv_bytes > 0 && st.conv_arena.base) {
      HIP_OK(hipMemcpyAsync(conv_backup, st.conv_arena.base, conv_bytes, hipMemcpyDeviceToDevice, stream));
    }
    const size_t row_bytes = CheckedMulBytes(kv_dim, sizeof(float));
    for (size_t i = 0; i < sliding_app_indices.size(); ++i) {
      const DeviceKvSlot& slot = st.kv[size_t(sliding_app_indices[i])];
      const int n_save = std::min(verify_rows, slot.capacity);
      for (int r = 0; r < n_save; ++r) {
        const int idx = (captured_pos0 + r) % slot.capacity;
        const size_t dst_off = (i * size_t(swa_slots_per_app) + size_t(r)) * kv_dim;
        HIP_OK(hipMemcpyAsync(swa_k_backup + dst_off, slot.k + size_t(idx) * kv_dim, row_bytes,
                              hipMemcpyDeviceToDevice, stream));
        HIP_OK(hipMemcpyAsync(swa_v_backup + dst_off, slot.v + size_t(idx) * kv_dim, row_bytes,
                              hipMemcpyDeviceToDevice, stream));
      }
    }
  }

  void RestorePreVerify(Inkling2DeviceState& st, hipStream_t stream = nullptr) const {
    if (!(st.geom == geom)) throw std::invalid_argument("inkling2 gpu rollback: state geometry mismatch");
    if (captured_rows <= 0) throw std::logic_error("inkling2 gpu rollback: RestorePreVerify called before Capture");
    if (st.conv_pool_bytes != conv_bytes) {
      throw std::invalid_argument("inkling2 gpu rollback: conv_pool_bytes mismatch");
    }
    if (conv_bytes > 0 && st.conv_arena.base) {
      HIP_OK(hipMemcpyAsync(st.conv_arena.base, conv_backup, conv_bytes, hipMemcpyDeviceToDevice, stream));
    }
    const size_t row_bytes = CheckedMulBytes(kv_dim, sizeof(float));
    for (size_t i = 0; i < sliding_app_indices.size(); ++i) {
      const DeviceKvSlot& slot = st.kv[size_t(sliding_app_indices[i])];
      const int n_save = std::min(captured_rows, slot.capacity);
      for (int r = 0; r < n_save; ++r) {
        const int idx = (captured_pos0 + r) % slot.capacity;
        const size_t src_off = (i * size_t(swa_slots_per_app) + size_t(r)) * kv_dim;
        HIP_OK(hipMemcpyAsync(slot.k + size_t(idx) * kv_dim, swa_k_backup + src_off, row_bytes,
                              hipMemcpyDeviceToDevice, stream));
        HIP_OK(hipMemcpyAsync(slot.v + size_t(idx) * kv_dim, swa_v_backup + src_off, row_bytes,
                              hipMemcpyDeviceToDevice, stream));
      }
    }
    st.pos = captured_pos0;
  }
};

}  // namespace crucible::inkling2
