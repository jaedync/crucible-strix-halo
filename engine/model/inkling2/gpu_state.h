// HIP device state (KV cache + 48x4 FP32 short-conv rings) and activation workspace for inkling2_loop.
#pragma once

#include "../../exl3/exl3.h"
#include "../../gfx1151/common.h"
#include "arena_plan.h"
#include "geometry.h"
#include "gpu_arena.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

struct DeviceKvSlot {
  bool is_sliding = false;
  int capacity = 0;
  float* k = nullptr;  // [capacity, kv_dim]
  float* v = nullptr;  // [capacity, kv_dim]
};

struct DeviceConvSlot {
  int hist_len = 0;  // sconv_kernel - 1
  float* k = nullptr;     // [hist_len, kv_dim]
  float* v = nullptr;     // [hist_len, kv_dim]
  float* attn = nullptr;  // [hist_len, D]
  float* mlp = nullptr;   // [hist_len, D]
};

struct Inkling2DeviceState {
  Inkling2Geometry geom;
  int max_ctx = 0;
  int pos = 0;

  float* kv_pool = nullptr;
  size_t kv_pool_bytes = 0;
  float* conv_pool = nullptr;
  size_t conv_pool_bytes = 0;

  std::vector<DeviceKvSlot> kv;
  std::vector<DeviceConvSlot> conv;

  Inkling2DeviceState(const Inkling2Geometry& g, int max_context) : geom(g), max_ctx(max_context), pos(0) {
    if (!g.IsValid() || max_context <= 0) {
      throw std::invalid_argument("inkling2: invalid GPU state geometry or max_ctx");
    }
    const auto sched = g.BuildSchedule();
    const int apps = g.LogicalApps();
    const size_t kv_dim = size_t(g.kv_heads) * size_t(g.head_dim);
    const size_t d = size_t(g.hidden);
    const int hist = g.sconv_kernel > 1 ? (g.sconv_kernel - 1) : 0;

    kv.resize(size_t(apps));
    conv.resize(size_t(apps));

    size_t kv_elems = 0;
    size_t conv_elems = 0;
    const size_t apps_u = static_cast<size_t>(apps);
    std::vector<size_t> kv_k_off(apps_u), kv_v_off(apps_u);
    std::vector<size_t> ck_off(apps_u), cv_off(apps_u), ca_off(apps_u), cm_off(apps_u);
    for (const AppStep& s : sched) {
      const size_t slot = size_t(s.cache_slot);
      const int cap = s.is_full ? max_context : std::min(max_context, g.sliding_window);
      kv[slot].is_sliding = !s.is_full;
      kv[slot].capacity = cap;
      kv_k_off[slot] = kv_elems;
      kv_elems += size_t(cap) * kv_dim;
      kv_v_off[slot] = kv_elems;
      kv_elems += size_t(cap) * kv_dim;

      conv[slot].hist_len = hist;
      ck_off[slot] = conv_elems;
      conv_elems += size_t(hist) * kv_dim;
      cv_off[slot] = conv_elems;
      conv_elems += size_t(hist) * kv_dim;
      ca_off[slot] = conv_elems;
      conv_elems += size_t(hist) * d;
      cm_off[slot] = conv_elems;
      conv_elems += size_t(hist) * d;
    }

    kv_pool_bytes = CheckedMulBytes(kv_elems, sizeof(float));
    conv_pool_bytes = CheckedMulBytes(conv_elems, sizeof(float));
    if (kv_pool_bytes > 0) HIP_OK(hipMalloc(&kv_pool, kv_pool_bytes));
    if (conv_pool_bytes > 0) HIP_OK(hipMalloc(&conv_pool, conv_pool_bytes));

    for (int s = 0; s < apps; ++s) {
      kv[size_t(s)].k = kv_pool + kv_k_off[size_t(s)];
      kv[size_t(s)].v = kv_pool + kv_v_off[size_t(s)];
      conv[size_t(s)].k = conv_pool + ck_off[size_t(s)];
      conv[size_t(s)].v = conv_pool + cv_off[size_t(s)];
      conv[size_t(s)].attn = conv_pool + ca_off[size_t(s)];
      conv[size_t(s)].mlp = conv_pool + cm_off[size_t(s)];
    }
    Reset();
  }

  ~Inkling2DeviceState() {
    if (kv_pool) (void)hipFree(kv_pool);
    if (conv_pool) (void)hipFree(conv_pool);
  }

  Inkling2DeviceState(const Inkling2DeviceState&) = delete;
  Inkling2DeviceState& operator=(const Inkling2DeviceState&) = delete;

  void Reset(hipStream_t stream = nullptr) {
    pos = 0;
    if (kv_pool_bytes > 0) HIP_OK(hipMemsetAsync(kv_pool, 0, kv_pool_bytes, stream));
    if (conv_pool_bytes > 0) HIP_OK(hipMemsetAsync(conv_pool, 0, conv_pool_bytes, stream));
  }
};

struct InklingAttnPrepParams {
  const float* h_in;
  const float* blocks;
  const float* prev_blocks;
  const float* prev_h;
  const float* attn_query;
  const float* msg_queries;
  DeviceMessageGate ctrl[3];
  const float* norm[3];
  float* block_write_dst;
  float* msg_mlp_out;
  float* out[3];
  int n_blocks;
  int n_prev_blocks;
  int n_tokens;
  int hidden;
  int rank;
  int phys;
  float eps;
  uint8_t is_full;
  uint8_t is_boundary;
  uint8_t has_msg;
  uint8_t bf16_act;
};

struct Inkling2DeviceWorkspace {
  Inkling2Geometry geom;
  int max_tokens = 0;
  uint8_t* pool = nullptr;
  size_t pool_bytes = 0;

  int* tokens = nullptr;        // [R]
  float* h_cur = nullptr;       // [R, D]
  float* h_next = nullptr;      // [R, D]
  float* pre_h = nullptr;       // [R, D]
  float* prev_h = nullptr;      // [R, D]
  float* blocks = nullptr;      // [MaxBlockStates, R, D]
  float* pre_blocks = nullptr;  // [PreLoopBlocks, R, D]
  float* prev_blocks = nullptr; // [PrevPassBlocks, R, D]
  float* msg_mlp = nullptr;     // [R, D]

  float* q_in = nullptr;        // [R, D]
  float* k_in = nullptr;        // [R, D]
  float* v_in = nullptr;        // [R, D]
  float* q_lin = nullptr;       // [R, q_dim]
  float* k_lin = nullptr;       // [R, kv_dim]
  float* v_lin = nullptr;       // [R, kv_dim]
  float* rel_lin = nullptr;     // [R, r_dim]
  float* gate_lin = nullptr;    // [R, q_dim]
  float* bias_table = nullptr;  // [R, q_heads, max(rel_extent, sliding_window)]
  float* sinks = nullptr;       // [R, q_heads]
  float* attn_gated = nullptr;  // [R, q_dim]
  float* o_lin = nullptr;       // [R, D]
  float* residual = nullptr;    // [R, D]

  float* mlp_in = nullptr;      // [R, D]
  int* top_k_idx = nullptr;     // [R, top_k]
  float* top_k_w = nullptr;     // [R, top_k]
  float* expert_gu = nullptr;   // [R, top_k, 2 * moe_inter]
  float* expert_act = nullptr;  // [R, top_k, moe_inter]
  float* expert_out = nullptr;  // [R, top_k, D]
  float* logits = nullptr;      // [R, unpadded_vocab]

  // EXL3 mul1 scratch buffers for reusing engine/exl3/exl3.h directly.
  __half* exl3_xh = nullptr;
  float* exl3_partial = nullptr;
  unsigned* exl3_done = nullptr;
  crucible::LinJob* exl3_jobs = nullptr;
  crucible::GemvItem* exl3_items = nullptr;
  crucible::XfItem* exl3_in_xf = nullptr;
  crucible::XfItem* exl3_out_xf = nullptr;
  InklingAttnPrepParams* attn_prep_params = nullptr;  // [LogicalApps()] per-app slots
  std::vector<InklingAttnPrepParams> h_prep_slots;    // host backing alive for full ForwardTokensGpu stream

  Inkling2DeviceWorkspace(const Inkling2Geometry& g, int max_r) : geom(g), max_tokens(max_r) {
    if (!g.IsValid() || max_r <= 0) {
      throw std::invalid_argument("inkling2: invalid workspace geometry or max_tokens");
    }
    const size_t r = size_t(max_r);
    const size_t d = size_t(g.hidden);
    const size_t q_dim = size_t(g.q_heads) * size_t(g.head_dim);
    const size_t kv_dim = size_t(g.kv_heads) * size_t(g.head_dim);
    const size_t r_dim = size_t(g.q_heads) * size_t(g.d_rel);
    const size_t max_rel_ext = size_t(std::max(g.rel_extent, g.sliding_window));
    const size_t max_blocks = size_t(std::max(1, g.MaxBlockStates()));
    const size_t pre_b = size_t(std::max(1, g.PreLoopBlocks()));
    const size_t prev_b = size_t(std::max(1, g.PrevPassBlocks()));
    const size_t max_vocab_pad = size_t(((std::max(g.vocab, g.unpadded_vocab) + 127) / 128) * 128);
    const size_t max_io = std::max({d, q_dim, size_t(g.moe_inter), max_vocab_pad});

    size_t off = 0;
    auto reserve = [&](size_t bytes) {
      const size_t cur = off;
      off = CheckedAddBytes(off, Align256(bytes));
      return cur;
    };

    const size_t o_tokens = reserve(r * sizeof(int));
    const size_t o_h_cur = reserve(r * d * sizeof(float));
    const size_t o_h_next = reserve(r * d * sizeof(float));
    const size_t o_pre_h = reserve(r * d * sizeof(float));
    const size_t o_prev_h = reserve(r * d * sizeof(float));
    const size_t o_blocks = reserve(max_blocks * r * d * sizeof(float));
    const size_t o_pre_blocks = reserve(pre_b * r * d * sizeof(float));
    const size_t o_prev_blocks = reserve(prev_b * r * d * sizeof(float));
    const size_t o_msg_mlp = reserve(r * d * sizeof(float));

    const size_t o_q_in = reserve(r * d * sizeof(float));
    const size_t o_k_in = reserve(r * d * sizeof(float));
    const size_t o_v_in = reserve(r * d * sizeof(float));
    const size_t o_q_lin = reserve(r * q_dim * sizeof(float));
    const size_t o_k_lin = reserve(r * kv_dim * sizeof(float));
    const size_t o_v_lin = reserve(r * kv_dim * sizeof(float));
    const size_t o_rel_lin = reserve(r * r_dim * sizeof(float));
    const size_t o_gate_lin = reserve(r * q_dim * sizeof(float));
    const size_t o_bias = reserve(r * size_t(g.q_heads) * max_rel_ext * sizeof(float));
    const size_t o_sinks = reserve(r * size_t(g.q_heads) * sizeof(float));
    const size_t o_attn_gated = reserve(r * q_dim * sizeof(float));
    const size_t o_o_lin = reserve(r * d * sizeof(float));
    const size_t o_residual = reserve(r * d * sizeof(float));

    const size_t o_mlp_in = reserve(r * d * sizeof(float));
    const size_t o_topk_idx = reserve(r * size_t(g.top_k) * sizeof(int));
    const size_t o_topk_w = reserve(r * size_t(g.top_k) * sizeof(float));
    const size_t o_egu = reserve(r * size_t(g.top_k) * size_t(2 * g.moe_inter) * sizeof(float));
    const size_t o_eact = reserve(r * size_t(g.top_k) * size_t(g.moe_inter) * sizeof(float));
    const size_t o_eout = reserve(r * size_t(g.top_k) * d * sizeof(float));
    const size_t o_logits = reserve(r * max_vocab_pad * sizeof(float));

    const size_t exl3_r = std::min(r, size_t(8));
    const size_t o_xh = reserve(exl3_r * max_io * sizeof(__half));
    const size_t o_part = reserve(exl3_r * max_io * sizeof(float));
    const size_t o_done = reserve(((max_io + 127) / 128) * sizeof(unsigned));
    const size_t o_jobs = reserve(sizeof(crucible::LinJob));
    const size_t o_items = reserve(((max_io + 127) / 128) * sizeof(crucible::GemvItem));
    const size_t o_in_xf = reserve(exl3_r * ((max_io + 127) / 128) * sizeof(crucible::XfItem));
    const size_t o_out_xf = reserve(exl3_r * ((max_io + 127) / 128) * sizeof(crucible::XfItem));
    const size_t o_prep = reserve(size_t(g.LogicalApps()) * sizeof(InklingAttnPrepParams));
    h_prep_slots.resize(size_t(g.LogicalApps()));

    pool_bytes = off;
    HIP_OK(hipMalloc(&pool, pool_bytes));

    auto ptr = [&](size_t o) { return pool + o; };
    tokens = reinterpret_cast<int*>(ptr(o_tokens));
    h_cur = reinterpret_cast<float*>(ptr(o_h_cur));
    h_next = reinterpret_cast<float*>(ptr(o_h_next));
    pre_h = reinterpret_cast<float*>(ptr(o_pre_h));
    prev_h = reinterpret_cast<float*>(ptr(o_prev_h));
    blocks = reinterpret_cast<float*>(ptr(o_blocks));
    pre_blocks = reinterpret_cast<float*>(ptr(o_pre_blocks));
    prev_blocks = reinterpret_cast<float*>(ptr(o_prev_blocks));
    msg_mlp = reinterpret_cast<float*>(ptr(o_msg_mlp));

    q_in = reinterpret_cast<float*>(ptr(o_q_in));
    k_in = reinterpret_cast<float*>(ptr(o_k_in));
    v_in = reinterpret_cast<float*>(ptr(o_v_in));
    q_lin = reinterpret_cast<float*>(ptr(o_q_lin));
    k_lin = reinterpret_cast<float*>(ptr(o_k_lin));
    v_lin = reinterpret_cast<float*>(ptr(o_v_lin));
    rel_lin = reinterpret_cast<float*>(ptr(o_rel_lin));
    gate_lin = reinterpret_cast<float*>(ptr(o_gate_lin));
    bias_table = reinterpret_cast<float*>(ptr(o_bias));
    sinks = reinterpret_cast<float*>(ptr(o_sinks));
    attn_gated = reinterpret_cast<float*>(ptr(o_attn_gated));
    o_lin = reinterpret_cast<float*>(ptr(o_o_lin));
    residual = reinterpret_cast<float*>(ptr(o_residual));

    mlp_in = reinterpret_cast<float*>(ptr(o_mlp_in));
    top_k_idx = reinterpret_cast<int*>(ptr(o_topk_idx));
    top_k_w = reinterpret_cast<float*>(ptr(o_topk_w));
    expert_gu = reinterpret_cast<float*>(ptr(o_egu));
    expert_act = reinterpret_cast<float*>(ptr(o_eact));
    expert_out = reinterpret_cast<float*>(ptr(o_eout));
    logits = reinterpret_cast<float*>(ptr(o_logits));

    exl3_xh = reinterpret_cast<__half*>(ptr(o_xh));
    exl3_partial = reinterpret_cast<float*>(ptr(o_part));
    exl3_done = reinterpret_cast<unsigned*>(ptr(o_done));
    exl3_jobs = reinterpret_cast<crucible::LinJob*>(ptr(o_jobs));
    exl3_items = reinterpret_cast<crucible::GemvItem*>(ptr(o_items));
    exl3_in_xf = reinterpret_cast<crucible::XfItem*>(ptr(o_in_xf));
    exl3_out_xf = reinterpret_cast<crucible::XfItem*>(ptr(o_out_xf));
    attn_prep_params = reinterpret_cast<InklingAttnPrepParams*>(ptr(o_prep));
  }

  ~Inkling2DeviceWorkspace() {
    if (pool) (void)hipFree(pool);
  }

  Inkling2DeviceWorkspace(const Inkling2DeviceWorkspace&) = delete;
  Inkling2DeviceWorkspace& operator=(const Inkling2DeviceWorkspace&) = delete;
};

}  // namespace crucible::inkling2
