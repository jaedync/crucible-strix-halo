// Fused gfx1151 (wave32) HIP kernels, device weight uploader, KV state, workspace, and orchestrators
// for the Inkling 2 Mini DSpark MTP drafter (3-layer bidirectional GQA + SwiGLU + sequential Markov RNN head).
// Matches the verified Phase 3A host FP32 oracle (engine/model/inkling2/mtp_cpu_forward.h).
//
// R2-L3 contract note (local-layer SWA): local layers (e.g. [0, 2]) keep a fixed sliding_window context KV ring
// holding [max(0, anchor_pos - sliding_window), anchor_pos - 1]. In bidirectional cross+self block attention
// (is_causal = false) over [K_ctx, K_self], every draft query attends to all ctx_len = min(anchor_pos, sliding_window)
// valid ring entries plus all block_size self-block entries, matching mtp_cpu_forward.h identically.
#pragma once

#include "../../gfx1151/common.h"
#include "arena_plan.h"
#include "gpu_arena.h"
#include "gpu_moe_kernels.h"
#include "gpu_state.h"
#include "mtp_cpu_forward.h"
#include "mtp_geometry.h"
#include "mtp_pack.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::inkling2 {

inline constexpr int kMaxMtpTaps = 16;
inline constexpr int kMaxMtpHeadDim = 256;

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
  int* draft_tok = nullptr;     // [1]

  Inkling2MtpDeviceWorkspace(const Inkling2MtpGeometry& g, int max_warm_tok = 64, int unembed_stride = 0)
      : geom(g), max_warm_tokens(max_warm_tok) {
    if (!g.IsValid()) throw std::invalid_argument("inkling2 mtp gpu workspace: invalid geometry");
    if (max_warm_tok <= 0) throw std::invalid_argument("inkling2 mtp gpu workspace: max_warm_tokens must be positive");
    if (unembed_stride < 0) {
      throw std::invalid_argument("inkling2 mtp gpu workspace: unembed_stride must be nonnegative");
    }
    const size_t vocab_max = size_t(std::max(g.vocab, g.unpadded_vocab));
    const size_t min_stride = std::max(vocab_max, CheckedAlignUp(vocab_max, 128));
    max_unembed_stride = unembed_stride > 0 ? std::max(unembed_stride, int(min_stride)) : int(min_stride);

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
    add(sizeof(int));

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
    draft_tok = reinterpret_cast<int*>(alloc(sizeof(int)));
  }

  Inkling2MtpDeviceWorkspace(const Inkling2MtpDeviceWorkspace&) = delete;
  Inkling2MtpDeviceWorkspace& operator=(const Inkling2MtpDeviceWorkspace&) = delete;
};

// Validates and uploads host FP32 DSpark MTP weights into a single 256B-aligned DeviceArena.
inline Inkling2MtpDeviceWeights UploadInkling2MtpDenseWeights(const Inkling2MtpWeights& w) {
  const auto& g = w.geom;
  if (!g.IsValid()) throw std::invalid_argument("inkling2 mtp gpu upload: invalid geometry");
  if (g.num_taps > kMaxMtpTaps || g.head_dim > kMaxHeadDim) {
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

  size_t total = 0;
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
    RequireVecSize(lw.q_proj, CheckedMulBytes(q_dim, d), "mtp.layer.q_proj");
    RequireVecSize(lw.k_proj, CheckedMulBytes(kv_dim, d), "mtp.layer.k_proj");
    RequireVecSize(lw.v_proj, CheckedMulBytes(kv_dim, d), "mtp.layer.v_proj");
    RequireVecSize(lw.o_proj, CheckedMulBytes(d, q_dim), "mtp.layer.o_proj");
    RequireVecSize(lw.k_proj_ctx, CheckedMulBytes(kv_dim, d), "mtp.layer.k_proj_ctx");
    RequireVecSize(lw.v_proj_ctx, CheckedMulBytes(kv_dim, d), "mtp.layer.v_proj_ctx");
    RequireVecSize(lw.gate_proj, CheckedMulBytes(inter, d), "mtp.layer.gate_proj");
    RequireVecSize(lw.up_proj, CheckedMulBytes(inter, d), "mtp.layer.up_proj");
    RequireVecSize(lw.down_proj, CheckedMulBytes(d, inter), "mtp.layer.down_proj");

    add_vec(lw.input_layernorm);
    add_vec(lw.dflare_norm);
    add_vec(lw.post_attention_layernorm);
    add_vec(lw.q_norm);
    add_vec(lw.k_norm);
    add_vec(lw.k_norm_ctx);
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

// ---------------------------------------------------------------------------
// Kernel M1: Softmax tap fusion + RMSNorm (dflare_norm / markov_dflare_norm)
// ---------------------------------------------------------------------------
// Grid: n_tokens, Block: 256.
__global__ void __launch_bounds__(256) InklingMtpFuseRmsNormKernel(
    const float* __restrict__ taps, const float* __restrict__ fuse_logits,
    const float* __restrict__ norm_w, int n_tokens, int num_taps, int hidden, float eps,
    float* __restrict__ out) {
  const int t = blockIdx.x;
  if (t >= n_tokens) return;
  const int tid = threadIdx.x;

  __shared__ float s_probs[kMaxMtpTaps];
  __shared__ float s_red[8];

  if (tid == 0) {
    float max_v = -INFINITY;
    for (int k = 0; k < num_taps; ++k) max_v = fmaxf(max_v, fuse_logits[k]);
    float sum_e = 0.0f;
    for (int k = 0; k < num_taps; ++k) {
      s_probs[k] = expf(fuse_logits[k] - max_v);
      sum_e += s_probs[k];
    }
    const float inv = 1.0f / sum_e;
    for (int k = 0; k < num_taps; ++k) s_probs[k] *= inv;
  }
  __syncthreads();

  const float* tok_taps = taps + size_t(t) * size_t(num_taps) * size_t(hidden);
  float* dst = out + size_t(t) * size_t(hidden);

  float sq = 0.0f;
  for (int i = tid; i < hidden; i += 256) {
    float acc = 0.0f;
    for (int k = 0; k < num_taps; ++k) {
      acc += s_probs[k] * tok_taps[size_t(k) * size_t(hidden) + size_t(i)];
    }
    dst[i] = acc;
    sq += acc * acc;
  }
  const float inv_rms = rsqrtf(crucible::BlockSum<256>(sq, s_red) / float(hidden) + eps);
  for (int i = tid; i < hidden; i += 256) {
    dst[i] = dst[i] * inv_rms * norm_w[i];
  }
}

// ---------------------------------------------------------------------------
// Kernel M2: Per-head RMSNorm + half-split NeoX RoPE (pairs (i, i + head_dim/2))
// ---------------------------------------------------------------------------
// Grid: (heads, n_tokens), Block: 256. Supports head_dim <= 256, even.
__global__ void __launch_bounds__(256) InklingMtpHeadRmsNormNeoXRoPEKernel(
    float* __restrict__ x, const float* __restrict__ norm_w,
    int n_tokens, int heads, int head_dim, int pos0, float eps, float rope_theta) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  if (h >= heads || t >= n_tokens) return;
  const int tid = threadIdx.x;

  __shared__ float s_x[kMaxMtpHeadDim];
  __shared__ float s_red[8];

  float* xh = x + (size_t(t) * size_t(heads) + size_t(h)) * size_t(head_dim);
  float v = 0.0f;
  if (tid < head_dim) {
    v = xh[tid];
    s_x[tid] = v;
  }
  const float inv_rms = rsqrtf(crucible::BlockSum<256>(tid < head_dim ? v * v : 0.0f, s_red) / float(head_dim) + eps);
  if (tid < head_dim) {
    s_x[tid] = s_x[tid] * inv_rms * norm_w[tid];
  }
  __syncthreads();

  const int half = head_dim >> 1;
  if (tid < half) {
    const double log_theta = log(double(rope_theta));
    const double inv_freq = exp(-double(tid) * 2.0 * log_theta / double(head_dim));
    const double angle = double(pos0 + t) * inv_freq;
    const float c = float(cos(angle));
    const float s = float(sin(angle));
    const float x0 = s_x[tid];
    const float x1 = s_x[tid + half];
    xh[tid] = x0 * c - x1 * s;
    xh[tid + half] = x1 * c + x0 * s;
  }
}

// ---------------------------------------------------------------------------
// Kernel M3: Race-free context KV cache write (sliding ring or full linear)
// ---------------------------------------------------------------------------
// Grid: ((kv_dim + 255) / 256, keep), Block: 256. For sliding layers keep <= kv_cap.
__global__ void __launch_bounds__(256) InklingMtpKvWriteKernel(
    const float* __restrict__ k_src, const float* __restrict__ v_src,
    float* __restrict__ kv_k_dst, float* __restrict__ kv_v_dst,
    int pos0, int start_t, int keep, int kv_dim, int kv_cap, bool is_sliding) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int off = blockIdx.y;
  if (c >= kv_dim || off >= keep) return;
  const int t = start_t + off;
  const int pos = pos0 + t;
  const int dst_row = is_sliding ? (pos % kv_cap) : pos;
  const size_t src = size_t(t) * size_t(kv_dim) + size_t(c);
  const size_t dst = size_t(dst_row) * size_t(kv_dim) + size_t(c);
  kv_k_dst[dst] = k_src[src];
  kv_v_dst[dst] = v_src[src];
}

// ---------------------------------------------------------------------------
// Kernel M4: Build initial draft block [anchor_embed, mask_embed, ..., mask_embed]
// ---------------------------------------------------------------------------
// Grid: block_size, Block: 256.
__global__ void __launch_bounds__(256) InklingMtpBuildBlockKernel(
    const float* __restrict__ anchor_embed, const float* __restrict__ mask_embed,
    int block_size, int hidden, float* __restrict__ x_out) {
  const int j = blockIdx.x;
  if (j >= block_size) return;
  const float* src = (j == 0) ? anchor_embed : mask_embed;
  float* dst = x_out + size_t(j) * size_t(hidden);
  for (int i = threadIdx.x; i < hidden; i += 256) dst[i] = src[i];
}

// ---------------------------------------------------------------------------
// Kernel M5: Per-row RMSNorm (input_layernorm, post_attention_layernorm, final_norm)
// ---------------------------------------------------------------------------
// Grid: n_tokens, Block: 256.
__global__ void __launch_bounds__(256) InklingMtpRmsNormKernel(
    const float* __restrict__ in, const float* __restrict__ weight,
    int n_tokens, int hidden, float eps, float* __restrict__ out) {
  const int t = blockIdx.x;
  if (t >= n_tokens) return;
  const int tid = threadIdx.x;
  const float* src = in + size_t(t) * size_t(hidden);
  float* dst = out + size_t(t) * size_t(hidden);
  __shared__ float s_red[8];

  float sq = 0.0f;
  for (int i = tid; i < hidden; i += 256) {
    const float v = src[i];
    sq += v * v;
  }
  const float inv_rms = rsqrtf(crucible::BlockSum<256>(sq, s_red) / float(hidden) + eps);
  for (int i = tid; i < hidden; i += 256) {
    dst[i] = src[i] * inv_rms * weight[i];
  }
}

// ---------------------------------------------------------------------------
// Kernel M6: Bidirectional GQA attention over [context KV, self_kv[0..block_size-1]]
// ---------------------------------------------------------------------------
// Grid: (q_heads, block_size), Block: 256 (8 waves x 32 lanes). Supports head_dim <= 128.
__global__ void __launch_bounds__(256) InklingMtpBidirGqaKernel(
    const float* __restrict__ q_blk, const float* __restrict__ kv_k, const float* __restrict__ kv_v,
    const float* __restrict__ k_self, const float* __restrict__ v_self,
    int block_size, int anchor_pos, int q_heads, int kv_heads, int head_dim,
    int sliding_window, int kv_cap, bool is_local, float* __restrict__ attn_out) {
  const int h = blockIdx.x;
  const int j = blockIdx.y;
  if (h >= q_heads || j >= block_size) return;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int gqa = q_heads / kv_heads;
  const int kvh = h / gqa;
  const int kv_dim = kv_heads * head_dim;
  const int ctx_start = is_local ? (anchor_pos > sliding_window ? anchor_pos - sliding_window : 0) : 0;
  const int ctx_len = anchor_pos - ctx_start;
  const int total_keys = ctx_len + block_size;
  const float inv_sqrt_hd = rsqrtf(float(head_dim));

  __shared__ float s_q[kMaxHeadDim];
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][kMaxHeadDim];

  const float* qh = q_blk + (size_t(j) * size_t(q_heads) + size_t(h)) * size_t(head_dim);
  if (tid < head_dim) s_q[tid] = qh[tid];
  __syncthreads();

  float m_w = -INFINITY;
  float l_w = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int ki = wave; ki < total_keys; ki += 8) {
    const float* kh = nullptr;
    const float* vh = nullptr;
    if (ki < ctx_len) {
      const int pk = ctx_start + ki;
      const size_t k_idx = size_t(is_local ? (pk % kv_cap) : pk);
      kh = kv_k + k_idx * size_t(kv_dim) + size_t(kvh * head_dim);
      vh = kv_v + k_idx * size_t(kv_dim) + size_t(kvh * head_dim);
    } else {
      const size_t sj = size_t(ki - ctx_len);
      kh = k_self + sj * size_t(kv_dim) + size_t(kvh * head_dim);
      vh = v_self + sj * size_t(kv_dim) + size_t(kvh * head_dim);
    }

    float dot = 0.0f;
    if (lane < head_dim) dot += s_q[lane] * kh[lane];
    if (lane + 32 < head_dim) dot += s_q[lane + 32] * kh[lane + 32];
    if (lane + 64 < head_dim) dot += s_q[lane + 64] * kh[lane + 64];
    if (lane + 96 < head_dim) dot += s_q[lane + 96] * kh[lane + 96];
    const float sc = crucible::WaveSum(dot) * inv_sqrt_hd;

    const float m_new = fmaxf(m_w, sc);
    const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
    const float beta = expf(sc - m_new);
    l_w = l_w * alpha + beta;
    m_w = m_new;
    if (lane < head_dim) acc0 = acc0 * alpha + beta * vh[lane];
    if (lane + 32 < head_dim) acc1 = acc1 * alpha + beta * vh[lane + 32];
    if (lane + 64 < head_dim) acc2 = acc2 * alpha + beta * vh[lane + 64];
    if (lane + 96 < head_dim) acc3 = acc3 * alpha + beta * vh[lane + 96];
  }

  if (lane == 0) {
    s_m[wave] = m_w;
    s_l[wave] = l_w;
  }
  if (lane < head_dim) s_o[wave][lane] = acc0;
  if (lane + 32 < head_dim) s_o[wave][lane + 32] = acc1;
  if (lane + 64 < head_dim) s_o[wave][lane + 64] = acc2;
  if (lane + 96 < head_dim) s_o[wave][lane + 96] = acc3;
  __syncthreads();

  if (tid < head_dim) {
    float m_global = -INFINITY;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) m_global = fmaxf(m_global, s_m[w]);
    }
    float sum_e = 0.0f;
    float out_v = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) {
        const float ws = expf(s_m[w] - m_global);
        sum_e += s_l[w] * ws;
        out_v += s_o[w][tid] * ws;
      }
    }
    attn_out[(size_t(j) * size_t(q_heads) + size_t(h)) * size_t(head_dim) + size_t(tid)] = out_v / sum_e;
  }
}

// ---------------------------------------------------------------------------
// Kernel M7: In-place residual add + standard SiLU SwiGLU (no softcap)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingMtpResidualAddKernel(
    float* __restrict__ x, const float* __restrict__ delta, int n_tokens, int hidden) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= hidden || t >= n_tokens) return;
  const size_t idx = size_t(t) * size_t(hidden) + size_t(c);
  x[idx] += delta[idx];
}

__global__ void __launch_bounds__(256) InklingMtpSwigluKernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    size_t total, float* __restrict__ act_out) {
  const size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
  if (idx >= total) return;
  const float g = gate[idx];
  act_out[idx] = (g * DevSigmoid(g)) * up[idx];
}

// ---------------------------------------------------------------------------
// Kernel M8: Sequential Markov RNN head kernels (build input, gate update, hidden out, argmax)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingMtpBuildRnnInputKernel(
    const float* __restrict__ rnn_state, const float* __restrict__ markov_w1,
    const int* __restrict__ prev_tok_ptr, const float* __restrict__ h_blk_step,
    const float* __restrict__ f_rnn, int markov_rank, int hidden, int vocab,
    float* __restrict__ rnn_in) {
  const int total = 2 * markov_rank + 2 * hidden;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= total) return;
  if (i < markov_rank) {
    rnn_in[i] = rnn_state[i];
  } else if (i < 2 * markov_rank) {
    int tok = *prev_tok_ptr;
    if (tok < 0 || tok >= vocab) tok = 0;
    rnn_in[i] = markov_w1[size_t(tok) * size_t(markov_rank) + size_t(i - markov_rank)];
  } else if (i < 2 * markov_rank + hidden) {
    rnn_in[i] = h_blk_step[i - 2 * markov_rank];
  } else {
    rnn_in[i] = f_rnn[i - (2 * markov_rank + hidden)];
  }
}

__global__ void __launch_bounds__(256) InklingMtpMarkovGateUpdateKernel(
    const float* __restrict__ joint, const float* __restrict__ rnn_proj_b,
    int markov_rank, float* __restrict__ rnn_state, float* __restrict__ latent_out) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= markov_rank) return;
  const float j0 = joint[i] + rnn_proj_b[i];
  const float j1 = joint[markov_rank + i] + rnn_proj_b[markov_rank + i];
  const float j2 = joint[2 * markov_rank + i] + rnn_proj_b[2 * markov_rank + i];
  const float g_val = DevSigmoid(j0);
  const float cand = tanhf(j1);
  latent_out[i] = tanhf(j2);
  rnn_state[i] = g_val * rnn_state[i] + (1.0f - g_val) * cand;
}

__global__ void __launch_bounds__(256) InklingMtpHiddenOutAddKernel(
    const float* __restrict__ h_blk_step, const float* __restrict__ h_delta,
    const float* __restrict__ hidden_out_b, int hidden, float* __restrict__ h_eff_out) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= hidden) return;
  h_eff_out[i] = h_blk_step[i] + h_delta[i] + hidden_out_b[i];
}

__global__ void __launch_bounds__(256) InklingMtpArgmaxKernel(
    const float* __restrict__ logits, int unpadded_vocab, int* __restrict__ out_tok) {
  const int tid = threadIdx.x;
  __shared__ float s_val[256];
  __shared__ int s_idx[256];

  float best_v = -INFINITY;
  int best_i = 0;
  for (int i = tid; i < unpadded_vocab; i += 256) {
    const float v = logits[i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float ov = s_val[tid + stride];
      const int oi = s_idx[tid + stride];
      if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
        s_val[tid] = ov;
        s_idx[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) *out_tok = s_idx[0];
}

// ---------------------------------------------------------------------------
// Linear dispatcher helper for MTP (dense FP32 or EXL3 via target_ws)
// ---------------------------------------------------------------------------
inline void RunInkling2MtpLinear(const Inkling2LinearRef& lin, const float* x, int n_tokens, int out_stride,
                                 float* y, Inkling2DeviceWorkspace* exl3_ws, hipStream_t stream) {
  if (lin.in_dim <= 0 || lin.out_dim <= 0 || out_stride < lin.out_dim) {
    throw std::invalid_argument("inkling2 mtp gpu: invalid linear dimensions or out_stride < out_dim");
  }
  if (lin.IsExl3()) {
    if (!exl3_ws) throw std::invalid_argument("inkling2 mtp gpu: EXL3 linear requires target workspace");
    LaunchInkling2Exl3Linear(lin, x, n_tokens, out_stride, y, *exl3_ws, stream);
  } else {
    if (!lin.dense_w) throw std::invalid_argument("inkling2 mtp gpu: dense linear weight is null");
    InklingDenseLinearKernel<<<dim3((lin.out_dim + 7) / 8, n_tokens), 256, 0, stream>>>(
        x, lin.dense_w, n_tokens, lin.in_dim, lin.out_dim, out_stride, y);
    HIP_OK(hipGetLastError());
  }
}

// ---------------------------------------------------------------------------
// Host Orchestrator 1: WarmMtpContextGpu (matches WarmMtpContext in mtp_cpu_forward.h)
// ---------------------------------------------------------------------------
inline void WarmMtpContextGpu(const Inkling2MtpDeviceWeights& dw, const float* h_target_taps, int n_tokens,
                              Inkling2MtpDeviceState& st, Inkling2MtpDeviceWorkspace& ws,
                              Inkling2DeviceWorkspace* exl3_ws = nullptr, hipStream_t stream = nullptr) {
  const auto& g = dw.geom;
  if (!g.IsValid()) throw std::invalid_argument("inkling2 mtp gpu: invalid weights geometry");
  if (g.num_taps > kMaxMtpTaps || g.head_dim > kMaxHeadDim) {
    throw std::invalid_argument("inkling2 mtp gpu: num_taps or head_dim exceeds GPU kernel limits");
  }
  if (!(st.geom == g) || !(ws.geom == g)) throw std::invalid_argument("inkling2 mtp gpu: geometry mismatch");
  if (n_tokens < 0) throw std::invalid_argument("inkling2 mtp gpu: negative token count");
  if (n_tokens == 0) return;
  if (!h_target_taps) throw std::invalid_argument("inkling2 mtp gpu: null target_taps pointer");
  if (st.pos < 0 || st.pos > st.max_ctx || n_tokens > st.max_ctx - st.pos) {
    throw std::out_of_range("inkling2 mtp gpu: WarmMtpContextGpu exceeds state max_ctx");
  }
  if (!dw.arena.base || dw.layers.size() != size_t(g.layers) || st.kv.size() != size_t(g.layers)) {
    throw std::invalid_argument("inkling2 mtp gpu: uninitialized device weights or state");
  }

  const int d = g.hidden;
  const int kv_dim = g.kv_heads * g.head_dim;
  const size_t tap_stride = CheckedMulBytes(size_t(g.num_taps), size_t(d));

  int pos = st.pos;
  int offset = 0;
  while (offset < n_tokens) {
    const int chunk = std::min(ws.max_warm_tokens, n_tokens - offset);
    const size_t chunk_bytes = CheckedMul3(size_t(chunk), tap_stride, sizeof(float));
    HIP_OK(hipMemcpyAsync(ws.taps, h_target_taps + size_t(offset) * tap_stride, chunk_bytes,
                          hipMemcpyHostToDevice, stream));

    for (int l = 0; l < g.layers; ++l) {
      const auto& lw = dw.layers[size_t(l)];
      const auto& kv_slot = st.kv[size_t(l)];
      InklingMtpFuseRmsNormKernel<<<chunk, 256, 0, stream>>>(
          ws.taps, dw.fuse_weight + size_t(l) * size_t(g.num_taps), lw.dflare_norm,
          chunk, g.num_taps, d, g.rms_norm_eps, ws.warm_c);
      HIP_OK(hipGetLastError());

      RunInkling2MtpLinear(lw.k_proj_ctx, ws.warm_c, chunk, kv_dim, ws.warm_k, exl3_ws, stream);
      InklingMtpHeadRmsNormNeoXRoPEKernel<<<dim3(g.kv_heads, chunk), 256, 0, stream>>>(
          ws.warm_k, lw.k_norm_ctx, chunk, g.kv_heads, g.head_dim, pos, g.rms_norm_eps, g.rope_theta);
      HIP_OK(hipGetLastError());

      RunInkling2MtpLinear(lw.v_proj_ctx, ws.warm_c, chunk, kv_dim, ws.warm_v, exl3_ws, stream);

      const int keep = kv_slot.is_sliding ? std::min(chunk, kv_slot.capacity) : chunk;
      const int start_t = chunk - keep;
      InklingMtpKvWriteKernel<<<dim3((kv_dim + 255) / 256, keep), 256, 0, stream>>>(
          ws.warm_k, ws.warm_v, kv_slot.k, kv_slot.v, pos, start_t, keep, kv_dim, kv_slot.capacity, kv_slot.is_sliding);
      HIP_OK(hipGetLastError());
    }

    if (offset + chunk == n_tokens) {
      const float* last_tap = ws.taps + size_t(chunk - 1) * tap_stride;
      InklingMtpFuseRmsNormKernel<<<1, 256, 0, stream>>>(
          last_tap, dw.fuse_weight + size_t(g.layers) * size_t(g.num_taps), dw.markov_dflare_norm,
          1, g.num_taps, d, g.rms_norm_eps, st.f_rnn);
      HIP_OK(hipGetLastError());
    }
    pos += chunk;
    offset += chunk;
  }
  HIP_OK(hipStreamSynchronize(stream));
  st.pos = pos;
}

// ---------------------------------------------------------------------------
// Host Orchestrator 2: ProposeMtpBlockGpu (matches ProposeMtpBlock in mtp_cpu_forward.h)
// ---------------------------------------------------------------------------
// Does NOT mutate `st`. Uses device anchor embedding `d_anchor_embed [hidden]` and `unembed_ref`
// (with optional `final_logit_softcap > 0`).
inline MtpProposal ProposeMtpBlockGpu(
    const Inkling2MtpDeviceWeights& dw, const Inkling2MtpDeviceState& st, int anchor_token_id,
    const float* d_anchor_embed, const Inkling2LinearRef& unembed_ref, float final_logit_softcap,
    Inkling2MtpDeviceWorkspace& ws, Inkling2DeviceWorkspace* exl3_ws = nullptr,
    bool capture_step_logits = true, hipStream_t stream = nullptr) {
  const auto& g = dw.geom;
  if (!g.IsValid()) throw std::invalid_argument("inkling2 mtp gpu: invalid weights geometry");
  if (g.num_taps > kMaxMtpTaps || g.head_dim > kMaxHeadDim) {
    throw std::invalid_argument("inkling2 mtp gpu: num_taps or head_dim exceeds GPU kernel limits");
  }
  if (!(st.geom == g) || !(ws.geom == g)) throw std::invalid_argument("inkling2 mtp gpu: geometry mismatch");
  if (!dw.arena.base || dw.layers.size() != size_t(g.layers) || st.kv.size() != size_t(g.layers)) {
    throw std::invalid_argument("inkling2 mtp gpu: uninitialized device weights or state");
  }
  if (!d_anchor_embed) throw std::invalid_argument("inkling2 mtp gpu: null anchor embedding pointer");
  if (anchor_token_id < 0 || anchor_token_id >= g.vocab) {
    throw std::out_of_range("inkling2 mtp gpu: anchor_token_id out of vocab");
  }
  if (st.pos < 0 || st.pos > st.max_ctx || g.block_size > st.max_ctx - st.pos) {
    throw std::out_of_range("inkling2 mtp gpu: draft block exceeds state max_ctx");
  }
  const int unembed_stride = unembed_ref.out_dim;
  if (unembed_stride > ws.max_unembed_stride || unembed_ref.in_dim != g.hidden ||
      unembed_ref.out_dim < g.unpadded_vocab) {
    throw std::invalid_argument("inkling2 mtp gpu: unembed dimensions incompatible with workspace or geometry");
  }

  const int b = g.block_size;
  const int d = g.hidden;
  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const int inter = g.intermediate;
  const int r = g.markov_rank;
  const int anchor_pos = st.pos;

  // Step 1: initial draft block [anchor_embed, mask_embed, ..., mask_embed].
  InklingMtpBuildBlockKernel<<<b, 256, 0, stream>>>(d_anchor_embed, dw.mask_embed, b, d, ws.x_cur);
  HIP_OK(hipGetLastError());

  // Step 2: 3 bidirectional GQA + SwiGLU transformer layers.
  const int d_blocks = (d + 255) / 256;
  const size_t total_inter = CheckedMulBytes(size_t(b), size_t(inter));
  const unsigned swiglu_blocks = static_cast<unsigned>((total_inter + 255u) / 256u);

  for (int l = 0; l < g.layers; ++l) {
    const auto& lw = dw.layers[size_t(l)];
    const auto& kv_slot = st.kv[size_t(l)];

    InklingMtpRmsNormKernel<<<b, 256, 0, stream>>>(ws.x_cur, lw.input_layernorm, b, d, g.rms_norm_eps, ws.h_norm);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(lw.q_proj, ws.h_norm, b, q_dim, ws.q_blk, exl3_ws, stream);
    InklingMtpHeadRmsNormNeoXRoPEKernel<<<dim3(g.q_heads, b), 256, 0, stream>>>(
        ws.q_blk, lw.q_norm, b, g.q_heads, g.head_dim, anchor_pos, g.rms_norm_eps, g.rope_theta);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(lw.k_proj, ws.h_norm, b, kv_dim, ws.k_self, exl3_ws, stream);
    InklingMtpHeadRmsNormNeoXRoPEKernel<<<dim3(g.kv_heads, b), 256, 0, stream>>>(
        ws.k_self, lw.k_norm, b, g.kv_heads, g.head_dim, anchor_pos, g.rms_norm_eps, g.rope_theta);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(lw.v_proj, ws.h_norm, b, kv_dim, ws.v_self, exl3_ws, stream);

    InklingMtpBidirGqaKernel<<<dim3(g.q_heads, b), 256, 0, stream>>>(
        ws.q_blk, kv_slot.k, kv_slot.v, ws.k_self, ws.v_self, b, anchor_pos,
        g.q_heads, g.kv_heads, g.head_dim, g.sliding_window, kv_slot.capacity, lw.is_local, ws.attn_out);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(lw.o_proj, ws.attn_out, b, d, ws.o_proj, exl3_ws, stream);
    InklingMtpResidualAddKernel<<<dim3(d_blocks, b), 256, 0, stream>>>(ws.x_cur, ws.o_proj, b, d);
    HIP_OK(hipGetLastError());

    InklingMtpRmsNormKernel<<<b, 256, 0, stream>>>(
        ws.x_cur, lw.post_attention_layernorm, b, d, g.rms_norm_eps, ws.h_norm);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(lw.gate_proj, ws.h_norm, b, inter, ws.gate, exl3_ws, stream);
    RunInkling2MtpLinear(lw.up_proj, ws.h_norm, b, inter, ws.up, exl3_ws, stream);
    InklingMtpSwigluKernel<<<swiglu_blocks, 256, 0, stream>>>(ws.gate, ws.up, total_inter, ws.act);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(lw.down_proj, ws.act, b, d, ws.o_proj, exl3_ws, stream);
    InklingMtpResidualAddKernel<<<dim3(d_blocks, b), 256, 0, stream>>>(ws.x_cur, ws.o_proj, b, d);
    HIP_OK(hipGetLastError());
  }

  // Step 3: final norm over block positions.
  InklingMtpRmsNormKernel<<<b, 256, 0, stream>>>(ws.x_cur, dw.final_norm, b, d, g.rms_norm_eps, ws.h_blk);
  HIP_OK(hipGetLastError());

  // Step 4: sequential Markov RNN head producing block_size - 1 draft tokens.
  HIP_OK(hipMemsetAsync(ws.rnn_state, 0, size_t(r) * sizeof(float), stream));
  HIP_OK(hipMemcpyAsync(ws.draft_tok, &anchor_token_id, sizeof(int), hipMemcpyHostToDevice, stream));

  Inkling2LinearRef rnn_proj_ref;
  rnn_proj_ref.in_dim = g.RnnProjInDim();
  rnn_proj_ref.out_dim = g.RnnProjOutDim();
  rnn_proj_ref.dense_w = dw.rnn_proj_w;

  Inkling2LinearRef hidden_out_ref;
  hidden_out_ref.in_dim = r;
  hidden_out_ref.out_dim = d;
  hidden_out_ref.dense_w = dw.hidden_out_w;

  const int rnn_in_blocks = (g.RnnProjInDim() + 255) / 256;
  const int rank_blocks = (r + 255) / 256;

  MtpProposal out;
  out.draft_tokens.reserve(size_t(b - 1));
  if (capture_step_logits) out.step_logits.reserve(size_t(b - 1));

  for (int step = 1; step < b; ++step) {
    const float* h_blk_step = ws.h_blk + size_t(step) * size_t(d);
    InklingMtpBuildRnnInputKernel<<<rnn_in_blocks, 256, 0, stream>>>(
        ws.rnn_state, dw.markov_w1, ws.draft_tok, h_blk_step, st.f_rnn, r, d, g.vocab, ws.rnn_in);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(rnn_proj_ref, ws.rnn_in, 1, g.RnnProjOutDim(), ws.rnn_joint, nullptr, stream);
    InklingMtpMarkovGateUpdateKernel<<<rank_blocks, 256, 0, stream>>>(
        ws.rnn_joint, dw.rnn_proj_b, r, ws.rnn_state, ws.rnn_latent);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(hidden_out_ref, ws.rnn_latent, 1, d, ws.h_delta, nullptr, stream);
    InklingMtpHiddenOutAddKernel<<<d_blocks, 256, 0, stream>>>(
        h_blk_step, ws.h_delta, dw.hidden_out_b, d, ws.h_eff);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(unembed_ref, ws.h_eff, 1, unembed_stride, ws.logits, exl3_ws, stream);
    if (final_logit_softcap > 0.0f) {
      InklingLogitSoftcapKernel<<<dim3((g.unpadded_vocab + 255) / 256, 1), 256, 0, stream>>>(
          ws.logits, 1, g.unpadded_vocab, unembed_stride, final_logit_softcap);
      HIP_OK(hipGetLastError());
    }

    InklingMtpArgmaxKernel<<<1, 256, 0, stream>>>(ws.logits, g.unpadded_vocab, ws.draft_tok);
    HIP_OK(hipGetLastError());

    int tok = 0;
    std::vector<float> step_row;
    if (capture_step_logits) {
      step_row.resize(size_t(g.unpadded_vocab));
    }
    bool pending_dma = false;
    struct DmaDrainGuard {
      bool& active;
      hipStream_t st;
      ~DmaDrainGuard() {
        if (active) (void)hipStreamSynchronize(st);
      }
    } dma_guard{pending_dma, stream};

    HIP_OK(hipMemcpyAsync(&tok, ws.draft_tok, sizeof(int), hipMemcpyDeviceToHost, stream));
    pending_dma = true;
    if (capture_step_logits) {
      HIP_OK(hipMemcpyAsync(step_row.data(), ws.logits, size_t(g.unpadded_vocab) * sizeof(float),
                            hipMemcpyDeviceToHost, stream));
    }
    HIP_OK(hipStreamSynchronize(stream));
    pending_dma = false;
    if (capture_step_logits) {
      out.step_logits.push_back(std::move(step_row));
    }
    out.draft_tokens.push_back(tok);
  }

  out.final_rnn_state.resize(size_t(r));
  HIP_OK(hipMemcpyAsync(out.final_rnn_state.data(), ws.rnn_state, size_t(r) * sizeof(float),
                        hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  return out;
}

}  // namespace crucible::inkling2
