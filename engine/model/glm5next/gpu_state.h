// HIP device per-slot KV/KDA state (BF16 KDA state + FP8 E4M3FN latent MLA KV + BF16 kpool=4 DSA indexer
// with rolling kpool tail, staying <= 1.7625 GiB/slot at 256K matching PlanGlm5NextSlotBytes) and shared
// activation/EXL3 scratch workspace for GLM-5.3-Flash (glm5_next).
#pragma once

#include "../../exl3/exl3.h"
#include "../../gfx1151/common.h"
#include "../../layers/numerics.h"
#include "arena_plan.h"
#include "config.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace crucible::glm5next {

// Unified linear weight reference (POD, no __global__ kernels so FFI and kernel TUs share it cleanly):
//   k == 0         => dense FP32 [out_dim, in_dim] (+ optional bias [out_dim])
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

  bool IsExl3() const noexcept { return k > 0 && tiles != nullptr; }
  bool IsValid() const noexcept { return in_dim > 0 && out_dim > 0 && (IsExl3() || dense_w != nullptr); }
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

struct Glm5NextMoeWmmaTask {
  int e;
  int row0;
  int count;
  int m0;
  int b0;
};

// Device-built deduplicated expert bucket for small-batch MoE (T in 2..16: MTP1/MTP3/CONC_2/CONC_4/CONC_4+MTP3).
// Each token picks K distinct experts, so any expert appears at most T <= 16 times per batch.
struct Glm5NextMoeDedupBucket {
  int e;
  int cnt;
  int tk_idx[16];
};

inline constexpr int kGlm5NextMoeDedupMaxTokens = 16;
inline constexpr int kGlm5NextMoeDedupMaxBuckets = 128;  // kGlm5NextMoeDedupMaxTokens * 8 experts/tok
inline constexpr int kGlm5NextMoeChunkTokens = 4096;
inline constexpr int kGlm5NextMlaPrefillChunk = kGlm5NextDefaultMlaPrefillChunk;  // 1024 (cuts W_uk/W_uv DRAM reads 4x!)
inline constexpr int kGlm5NextDsaScoreBatch = 64;
inline constexpr int kGlm5NextMaxMoeTasksPerBucket = 36864;
inline constexpr int kGlm5NextMoeTaskBuckets = 6;  // [0:guh_lo, 1:guh_hi, 2:gui, 3:dnh_lo, 4:dnh_hi, 5:dni]
inline constexpr int kGlm5NextMaxMoeTasks = kGlm5NextMoeTaskBuckets * kGlm5NextMaxMoeTasksPerBucket;

struct Glm5NextKdaSlotState {
  float* conv_state = nullptr;            // [kda_short_conv_kernel - 1, 3 * KdaProjWidth()] FP32
  uint16_t* recurrent_state_bf16 = nullptr;  // [kda_num_heads, kda_head_dim, kda_head_dim] BF16
};

struct Glm5NextMlaSlotState {
  uint8_t* latent_kv_fp8 = nullptr;       // [max_ctx, kv_lora_rank] FP8 E4M3FN
  float* latent_kv_scale = nullptr;       // [max_ctx] FP32
  uint16_t* idx_kpool_bf16 = nullptr;     // [ceil(max_ctx / index_kpool), index_head_dim] BF16 (null on shared MTP)
  float* idx_tail_k = nullptr;            // [index_kpool, index_head_dim] FP32 rolling tail block
  float* idx_tail_gate = nullptr;         // [index_kpool, index_head_dim] FP32 rolling tail gate scores
};

// One contiguous GPU allocation holding all recurrent KDA + FP8 MLA/DSA states for one serving slot.
// Exact size matches ComputeGlm5NextDeviceStateAllocBytes(cfg, max_ctx) <= PlanGlm5NextSlotBytes(cfg, max_ctx).
struct Glm5NextDeviceState {
  Glm5NextConfig cfg;
  int max_ctx = 0;
  int pos = 0;
  int mtp_warmed_pos = 0;
  int last_mla_layer = -1;
  uint8_t* base = nullptr;
  size_t total_bytes = 0;
  uint64_t state_uid = 0;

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
        state_uid(o.state_uid),
        kda(std::move(o.kda)),
        mla(std::move(o.mla)),
        mtp_mla(std::move(o.mtp_mla)),
        last_hidden(o.last_hidden) {
    o.base = nullptr;
    o.total_bytes = 0;
    o.last_hidden = nullptr;
  }

  void Reset(hipStream_t stream = nullptr) {
    if (base && total_bytes > 0) HIP_OK(hipMemsetAsync(base, 0, total_bytes, stream));
    pos = 0;
    mtp_warmed_pos = 0;
  }

  void Release() noexcept {
    if (base) {
      (void)hipFree(base);
      base = nullptr;
    }
    total_bytes = 0;
    last_hidden = nullptr;
  }
};

// Exact device-side snapshot of KDA conv + BF16 recurrent states, DSA rolling tail blocks + consecutive
// kpool rows (trunk + unshared MTP) for bit-exact multi-step (spec <= 3, T <= 4) MTP speculative rollback
// AND zero-replay per-step verify snapshots (steps 0, 1, 2 -> restores partial rejection in <1 ms without trunk replay!).
struct Glm5NextKdaRollbackBuffer {
  static constexpr int kMaxDraftTokens = 3;
  uint8_t* base = nullptr;
  size_t total_bytes = 0;
  size_t conv_bytes = 0;
  size_t state_bytes = 0;
  size_t tail_bytes = 0;
  size_t pool_row_bytes = 0;
  size_t hidden_bytes = 0;
  size_t per_kda_bytes = 0;
  size_t per_mla_bytes = 0;
  size_t mtp_idx_offset = 0;
  size_t hidden_offset = 0;
  // Zero-replay verify step snapshots (s = 0..kMaxDraftTokens-1): stores post-step-s trunk KDA + MLA state!
  size_t verify_snap_offset = 0;
  size_t verify_step_stride = 0;
  size_t verify_mla_rel_offset = 0;
  int max_drafts_cap = kMaxDraftTokens;
  int kpool = 4;
  int n_saved_blocks = 2;  // 1 + ceil(kMaxDraftTokens / kpool): covers all blocks touched by T <= 4 for any kpool >= 1
  int idx_dim = 0;
  int saved_pos = 0;
  int saved_mtp_warmed_pos = 0;
  int saved_tail_block = 0;
  int saved_max_blocks = 1;
  bool save_mtp_idx = false;
  int saved_mtp_block = 0;
  bool has_full_capture = false;
  std::vector<size_t> kda_layers;
  std::vector<size_t> mla_layers;
  std::vector<int> layer_to_kda_idx;
  std::vector<int> layer_to_mla_idx;

  Glm5NextKdaRollbackBuffer() = default;
  explicit Glm5NextKdaRollbackBuffer(const Glm5NextConfig& cfg, int max_drafts = kMaxDraftTokens) {
    const auto& g = cfg.geom;
    max_drafts_cap = std::clamp(max_drafts, 1, kMaxDraftTokens);
    kpool = std::max(1, g.index_kpool);
    n_saved_blocks = 2 + (max_drafts_cap / kpool);
    idx_dim = g.index_head_dim;
    conv_bytes = CheckedMul3(static_cast<size_t>(std::max(0, g.kda_short_conv_kernel - 1)),
                             CheckedMulBytes(3u, static_cast<size_t>(g.KdaProjWidth())), sizeof(float));
    state_bytes = CheckedMul4(static_cast<size_t>(g.kda_num_heads), static_cast<size_t>(g.kda_head_dim),
                              static_cast<size_t>(g.kda_head_dim), sizeof(uint16_t));
    tail_bytes = CheckedMul3(static_cast<size_t>(kpool), static_cast<size_t>(idx_dim), sizeof(float));
    pool_row_bytes = CheckedMulBytes(static_cast<size_t>(idx_dim), sizeof(uint16_t));
    hidden_bytes = CheckedMulBytes(static_cast<size_t>(g.hidden_size), sizeof(float));
    layer_to_kda_idx.assign(cfg.layer_types.size(), -1);
    layer_to_mla_idx.assign(cfg.layer_types.size(), -1);
    for (size_t l = 0; l < cfg.layer_types.size(); ++l) {
      if (cfg.layer_types[l] == LayerKind::kLinearKda) {
        layer_to_kda_idx[l] = static_cast<int>(kda_layers.size());
        kda_layers.push_back(l);
      } else {
        layer_to_mla_idx[l] = static_cast<int>(mla_layers.size());
        mla_layers.push_back(l);
      }
    }
    save_mtp_idx = (g.num_nextn_predict_layers > 0) && !(g.index_share_for_mtp_iteration && !mla_layers.empty());
    per_kda_bytes = CheckedAddBytes(Align256(conv_bytes), Align256(state_bytes));
    per_mla_bytes = CheckedAddBytes(CheckedAddBytes(Align256(tail_bytes), Align256(tail_bytes)),
                                    CheckedMulBytes(static_cast<size_t>(n_saved_blocks), Align256(pool_row_bytes)));
    const size_t kda_tot = CheckedMulBytes(kda_layers.size(), per_kda_bytes);
    const size_t trunk_mla_tot = CheckedMulBytes(mla_layers.size(), per_mla_bytes);
    mtp_idx_offset = CheckedAddBytes(kda_tot, trunk_mla_tot);
    hidden_offset = save_mtp_idx ? CheckedAddBytes(mtp_idx_offset, per_mla_bytes) : mtp_idx_offset;
    verify_snap_offset = CheckedAddBytes(hidden_offset, Align256(hidden_bytes));
    verify_mla_rel_offset = kda_tot;
    verify_step_stride = CheckedAddBytes(kda_tot, trunk_mla_tot);
    total_bytes = CheckedAddBytes(verify_snap_offset,
                                  CheckedMulBytes(static_cast<size_t>(max_drafts_cap), verify_step_stride));
    if (total_bytes > 0) HIP_OK(hipMalloc(&base, total_bytes));
  }
  ~Glm5NextKdaRollbackBuffer() {
    if (base) (void)hipFree(base);
  }
  Glm5NextKdaRollbackBuffer(const Glm5NextKdaRollbackBuffer&) = delete;
  Glm5NextKdaRollbackBuffer& operator=(const Glm5NextKdaRollbackBuffer&) = delete;

  float* VerifyKdaConvPtr(int step_idx, size_t layer_idx) const noexcept {
    if (step_idx < 0 || step_idx >= max_drafts_cap || layer_idx >= layer_to_kda_idx.size()) return nullptr;
    const int ki = layer_to_kda_idx[layer_idx];
    if (ki < 0 || conv_bytes == 0) return nullptr;
    const size_t off = verify_snap_offset + static_cast<size_t>(step_idx) * verify_step_stride +
                       static_cast<size_t>(ki) * per_kda_bytes;
    return reinterpret_cast<float*>(base + off);
  }

  uint16_t* VerifyKdaStatePtr(int step_idx, size_t layer_idx) const noexcept {
    if (step_idx < 0 || step_idx >= max_drafts_cap || layer_idx >= layer_to_kda_idx.size()) return nullptr;
    const int ki = layer_to_kda_idx[layer_idx];
    if (ki < 0) return nullptr;
    const size_t off = verify_snap_offset + static_cast<size_t>(step_idx) * verify_step_stride +
                       static_cast<size_t>(ki) * per_kda_bytes + Align256(conv_bytes);
    return reinterpret_cast<uint16_t*>(base + off);
  }

  uint8_t* VerifyMlaBasePtr(size_t layer_idx) const noexcept {
    if (layer_idx >= layer_to_mla_idx.size()) return nullptr;
    const int mi = layer_to_mla_idx[layer_idx];
    if (mi < 0 || !base) return nullptr;
    const size_t off = verify_snap_offset + verify_mla_rel_offset + static_cast<size_t>(mi) * per_mla_bytes;
    return base + off;
  }

  void CaptureVerifyMlaStep(int step_idx, size_t layer_idx, const Glm5NextMlaSlotState& m,
                            hipStream_t stream = nullptr) const {
    if (step_idx < 0 || step_idx >= max_drafts_cap || layer_idx >= layer_to_mla_idx.size()) return;
    const int mi = layer_to_mla_idx[layer_idx];
    if (mi < 0) return;
    size_t off = verify_snap_offset + static_cast<size_t>(step_idx) * verify_step_stride + verify_mla_rel_offset +
                 static_cast<size_t>(mi) * per_mla_bytes;
    HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_k, tail_bytes, hipMemcpyDeviceToDevice, stream));
    off += Align256(tail_bytes);
    HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_gate, tail_bytes, hipMemcpyDeviceToDevice, stream));
    off += Align256(tail_bytes);
    for (int bi = 0; bi < n_saved_blocks; ++bi) {
      const int blk = std::min(saved_tail_block + bi, saved_max_blocks - 1);
      HIP_OK(hipMemcpyAsync(base + off, m.idx_kpool_bf16 + static_cast<size_t>(blk) * static_cast<size_t>(idx_dim),
                            pool_row_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(pool_row_bytes);
    }
  }

  // Zero-replay partial-rejection restore: restores trunk KDA + MLA indexer to the EXACT post-step-(step_idx) state
  // (st.pos = saved_pos + step_idx + 1) in < 1 ms without re-running the 45-layer trunk!
  void RestoreVerifyStep(int step_idx, Glm5NextDeviceState& st, const float* trunk_h_at_step,
                         hipStream_t stream = nullptr) const {
    if (step_idx < 0 || step_idx >= max_drafts_cap) {
      throw std::invalid_argument("glm5_next rollback: verify step_idx out of range");
    }
    st.pos = saved_pos + step_idx + 1;
    size_t off = verify_snap_offset + static_cast<size_t>(step_idx) * verify_step_stride;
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
        HIP_OK(hipMemcpyAsync(m.idx_kpool_bf16 + static_cast<size_t>(blk) * static_cast<size_t>(idx_dim), base + off,
                              pool_row_bytes, hipMemcpyDeviceToDevice, stream));
        off += Align256(pool_row_bytes);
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
    if (save_mtp_idx && !st.mtp_mla.empty() && st.mtp_mla[0].idx_kpool_bf16) {
      size_t off = mtp_idx_offset;
      const auto& m = st.mtp_mla[0];
      HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_k, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_gate, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      for (int bi = 0; bi < n_saved_blocks; ++bi) {
        const int blk = std::min(saved_mtp_block + bi, saved_max_blocks - 1);
        HIP_OK(hipMemcpyAsync(base + off, m.idx_kpool_bf16 + static_cast<size_t>(blk) * static_cast<size_t>(idx_dim),
                              pool_row_bytes, hipMemcpyDeviceToDevice, stream));
        off += Align256(pool_row_bytes);
      }
    }
    HIP_OK(hipMemcpyAsync(base + hidden_offset, st.last_hidden, hidden_bytes, hipMemcpyDeviceToDevice, stream));
  }

  void RestoreMtpOnly(Glm5NextDeviceState& st, hipStream_t stream = nullptr) const {
    st.pos = saved_pos;
    st.mtp_warmed_pos = saved_mtp_warmed_pos;
    if (save_mtp_idx && !st.mtp_mla.empty() && st.mtp_mla[0].idx_kpool_bf16) {
      size_t off = mtp_idx_offset;
      auto& m = st.mtp_mla[0];
      HIP_OK(hipMemcpyAsync(m.idx_tail_k, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      HIP_OK(hipMemcpyAsync(m.idx_tail_gate, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      for (int bi = 0; bi < n_saved_blocks; ++bi) {
        const int blk = std::min(saved_mtp_block + bi, saved_max_blocks - 1);
        HIP_OK(hipMemcpyAsync(m.idx_kpool_bf16 + static_cast<size_t>(blk) * static_cast<size_t>(idx_dim), base + off,
                              pool_row_bytes, hipMemcpyDeviceToDevice, stream));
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
    auto cap_mla = [&](const Glm5NextMlaSlotState& m, int b0) {
      HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_k, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      HIP_OK(hipMemcpyAsync(base + off, m.idx_tail_gate, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      for (int bi = 0; bi < n_saved_blocks; ++bi) {
        const int blk = std::min(b0 + bi, saved_max_blocks - 1);
        HIP_OK(hipMemcpyAsync(base + off, m.idx_kpool_bf16 + static_cast<size_t>(blk) * static_cast<size_t>(idx_dim),
                              pool_row_bytes, hipMemcpyDeviceToDevice, stream));
        off += Align256(pool_row_bytes);
      }
    };
    for (size_t l : mla_layers) cap_mla(st.mla[l], saved_tail_block);
    if (save_mtp_idx && !st.mtp_mla.empty() && st.mtp_mla[0].idx_kpool_bf16) {
      cap_mla(st.mtp_mla[0], saved_mtp_block);
    }
    HIP_OK(hipMemcpyAsync(base + hidden_offset, st.last_hidden, hidden_bytes, hipMemcpyDeviceToDevice, stream));
  }

  // Restores ONLY unshared st.mtp_mla[0] indexer state (tail + kpool rows) and copies saved_last_hidden -> dst_prev_h,
  // used on multi-step all-accept when !share_mtp_idx so draft-contaminated kpool/tail rows are cleanly rebuilt.
  void RestoreMtpIdxAndPrevHidden(Glm5NextDeviceState& st, float* dst_prev_h, hipStream_t stream = nullptr) const {
    if (dst_prev_h && hidden_bytes > 0) {
      HIP_OK(hipMemcpyAsync(dst_prev_h, base + hidden_offset, hidden_bytes, hipMemcpyDeviceToDevice, stream));
    }
    if (!save_mtp_idx || st.mtp_mla.empty() || !st.mtp_mla[0].idx_kpool_bf16) return;
    size_t off = mtp_idx_offset;
    auto& m = st.mtp_mla[0];
    HIP_OK(hipMemcpyAsync(m.idx_tail_k, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
    off += Align256(tail_bytes);
    HIP_OK(hipMemcpyAsync(m.idx_tail_gate, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
    off += Align256(tail_bytes);
    for (int bi = 0; bi < n_saved_blocks; ++bi) {
      const int blk = std::min(saved_mtp_block + bi, saved_max_blocks - 1);
      HIP_OK(hipMemcpyAsync(m.idx_kpool_bf16 + static_cast<size_t>(blk) * static_cast<size_t>(idx_dim), base + off,
                            pool_row_bytes, hipMemcpyDeviceToDevice, stream));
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
    auto rst_mla = [&](Glm5NextMlaSlotState& m, int b0) {
      HIP_OK(hipMemcpyAsync(m.idx_tail_k, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      HIP_OK(hipMemcpyAsync(m.idx_tail_gate, base + off, tail_bytes, hipMemcpyDeviceToDevice, stream));
      off += Align256(tail_bytes);
      for (int bi = 0; bi < n_saved_blocks; ++bi) {
        const int blk = std::min(b0 + bi, saved_max_blocks - 1);
        HIP_OK(hipMemcpyAsync(m.idx_kpool_bf16 + static_cast<size_t>(blk) * static_cast<size_t>(idx_dim), base + off,
                              pool_row_bytes, hipMemcpyDeviceToDevice, stream));
        off += Align256(pool_row_bytes);
      }
    };
    for (size_t l : mla_layers) rst_mla(st.mla[l], saved_tail_block);
    if (save_mtp_idx && !st.mtp_mla.empty() && st.mtp_mla[0].idx_kpool_bf16) {
      rst_mla(st.mtp_mla[0], saved_mtp_block);
    }
    HIP_OK(hipMemcpyAsync(st.last_hidden, base + hidden_offset, hidden_bytes, hipMemcpyDeviceToDevice, stream));
  }
};

// Shared activation + EXL3 workspace for Glm5NextGpuModel prefill/decode/MTP passes.
struct Glm5NextDeviceWorkspace {
  Glm5NextConfig cfg;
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
  int* dsa_sel_indices = nullptr;          // [max(max_ctx, index_n_heads)]
  int* dsa_n_sel = nullptr;                // [1] device top-K output count
  int* dsa_sel_indices_batch = nullptr;    // [kGlm5NextDsaScoreBatch * index_topk]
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
  // Grouped MoE prefill buffers (chunked to kGlm5NextMoeChunkTokens = 2048).
  int moe_chunk_tokens = 1;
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
    int T = 0;
    bool last_row_only = false;
    hipGraphExec_t exec = nullptr;
  };
  static constexpr int kMaxDecodeGraphs = 6;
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
                                 bool last_row_only) const noexcept {
    for (int i = 0; i < kMaxDecodeGraphs; ++i) {
      const auto& e = decode_graphs[i];
      if (e.exec && e.state_uid == uid && e.dw_ptr == dw_p && e.snap_ptr == snap_p && e.T == T &&
          e.last_row_only == last_row_only) {
        return e.exec;
      }
    }
    return nullptr;
  }

  void StoreDecodeGraph(uint64_t uid, const void* dw_p, const void* snap_p, int T, bool last_row_only,
                        hipGraphExec_t exec) noexcept {
    const int idx = decode_graph_next;
    decode_graph_next = (decode_graph_next + 1) % kMaxDecodeGraphs;
    if (decode_graphs[idx].exec) (void)hipGraphExecDestroy(decode_graphs[idx].exec);
    decode_graphs[idx] = DecodeGraphEntry{uid, dw_p, snap_p, T, last_row_only, exec};
  }

  Glm5NextDeviceWorkspace() = default;
  Glm5NextDeviceWorkspace(const Glm5NextConfig& c, int max_rows, int max_ctx, int max_kda_rank = 256,
                          int max_logit_r = 0)
      : cfg(c),
        max_r(std::max(1, max_rows)),
        max_logit_rows(max_logit_r > 0 ? std::min(std::max(1, max_rows), max_logit_r) : std::max(1, max_rows)) {
    const auto& g = cfg.geom;
    if (!g.IsValid() || max_ctx <= 0) throw std::invalid_argument("glm5_next ws: invalid config or max_ctx");
    const size_t R = static_cast<size_t>(max_r);
    const size_t H = static_cast<size_t>(g.hidden_size);
    const size_t M = static_cast<size_t>(g.mhc ? g.hc_mult : 1);
    const size_t kw = static_cast<size_t>(g.KdaProjWidth());
    const size_t max_inter = static_cast<size_t>(
        std::max({g.intermediate_size, g.moe_intermediate_size, std::max(1, g.n_shared_experts) * g.moe_intermediate_size}));
    const size_t max_blocks = static_cast<size_t>((max_ctx + g.index_kpool - 1) / g.index_kpool);
    size_t max_non_vocab_io = std::max({H, 3u * kw, static_cast<size_t>(g.MlaQWidth()),
                                        static_cast<size_t>(g.MlaVWidth()), static_cast<size_t>(g.IndexerQWidth()),
                                        max_inter, 2u * H});
    if (cfg.has_vision) {
      const auto& v = cfg.vision;
      max_non_vocab_io = std::max({max_non_vocab_io, static_cast<size_t>(v.hidden_size),
                                   static_cast<size_t>(3 * v.hidden_size), static_cast<size_t>(v.MergedWidth()),
                                   static_cast<size_t>(v.intermediate_size), static_cast<size_t>(v.out_hidden_size),
                                   static_cast<size_t>(v.projection_intermediate_size)});
    }
    const size_t max_io = std::max(max_non_vocab_io, static_cast<size_t>(g.vocab_size));
    const size_t io_blocks = Align256(max_io) / 128 + 2;
    const int exl3_r = std::min(max_r, 384);
    const size_t exl3_partial_elems = std::max(
        CheckedMulBytes(static_cast<size_t>(exl3_r), max_non_vocab_io),
        CheckedMulBytes(static_cast<size_t>(max_logit_rows), static_cast<size_t>(g.vocab_size)));
    moe_chunk_tokens = std::min(max_r, kGlm5NextMoeChunkTokens);
    mla_prefill_chunk = std::min(max_r, kGlm5NextMlaPrefillChunk);
    const size_t moe_tk = static_cast<size_t>(moe_chunk_tokens) * static_cast<size_t>(std::max(1, g.num_experts_per_tok));
    const size_t moe_i = static_cast<size_t>(std::max(1, g.moe_intermediate_size));
    const size_t mhc_out = 2u * M + M * M;

    size_t off = 0;
    auto bump = [&](size_t bytes) -> size_t {
      const size_t cur = off;
      off = CheckedAddBytes(off, Align256(bytes));
      return cur;
    };

    const size_t tok_cap = std::max<size_t>(R, 32u);
    const size_t argmax_cap = std::max<size_t>(static_cast<size_t>(max_logit_rows), 32u);
    d_tokens_cap = static_cast<int>(tok_cap);
    d_argmax_prob_cap = static_cast<int>(argmax_cap);
    const size_t o_tok = bump(tok_cap * sizeof(int));
    const size_t o_argmax = bump(argmax_cap * sizeof(int));
    const size_t o_argmax_p = bump(argmax_cap * sizeof(float));
    // In default mode (!CRUCIBLE_EXACT), prefill (T >= 16) uses clamped IEEE-754 RNE FP16 mHC streams while decode
    // and batched verify stay FP32; size streams_a/b to cover max(R FP16 rows, max(16, max_logit_rows) FP32 rows)
    // so batched decode/verify never overflow for any max_r while freeing 134 MiB (2K) / 268 MiB (4K) RAM!
    const size_t min_f32_rows = std::max<size_t>(16u, static_cast<size_t>(max_logit_rows));
    streams_f32_full = (crucible::NumericsExact() || !g.mhc || M != 4u || (H & 3u) != 0u || R <= min_f32_rows);
    const size_t stream_bytes =
        streams_f32_full
            ? (R * M * H * sizeof(float))
            : std::max(R * M * H * sizeof(__half), min_f32_rows * M * H * sizeof(float));
    streams_f32_rows = (M > 0u && H > 0u) ? static_cast<int>(stream_bytes / (M * H * sizeof(float))) : 0;
    const size_t o_sa = bump(stream_bytes);
    const size_t o_sb = bump(stream_bytes);
    const size_t o_hpre = bump(R * M * sizeof(float));
    const size_t o_hpost = bump(R * M * sizeof(float));
    const size_t o_hres = bump(R * M * M * sizeof(float));
    const size_t o_mhc_p = bump(2u * R * mhc_out * sizeof(float));
    const size_t o_mhc_r = bump(R * sizeof(float));
    const size_t o_sin = bump(R * H * sizeof(float));
    const size_t o_snorm = bump(R * H * sizeof(float));
    const size_t o_sout = bump(R * H * sizeof(float));
    const size_t o_plh = bump(static_cast<size_t>(max_logit_rows) * H * sizeof(float));
    const size_t o_mtph = bump(R * H * sizeof(float));
    const size_t o_mtpdh = bump(H * sizeof(float));

    const size_t o_kqkv = bump(R * 3 * kw * sizeof(float));
    const size_t o_kqkv_c = bump(R * 3 * kw * sizeof(float));
    const size_t o_kfa = bump(R * static_cast<size_t>(max_kda_rank) * sizeof(float));
    const size_t o_kf = bump(R * kw * sizeof(float));
    const size_t o_kga = bump(R * static_cast<size_t>(max_kda_rank) * sizeof(float));
    const size_t o_kg = bump(R * kw * sizeof(float));
    const size_t o_kb = bump(R * static_cast<size_t>(g.kda_num_heads) * sizeof(float));
    const size_t o_kld = bump(R * kw * sizeof(float));
    const size_t o_kout = bump(R * kw * sizeof(float));

    const size_t o_mq_lo = bump(R * static_cast<size_t>(g.q_lora_rank) * sizeof(float));
    const size_t o_mq = bump(R * static_cast<size_t>(g.MlaQWidth()) * sizeof(float));
    const size_t o_mckv = bump(R * static_cast<size_t>(g.kv_lora_rank) * sizeof(float));
    const bool mla_64h_half_io = (g.num_attention_heads == 64 && g.kv_lora_rank == 512 &&
                                  (g.qk_nope_head_dim % 16) == 0 && (g.v_head_dim % 128) == 0);
    const size_t mqabs_bytes =
        mla_64h_half_io
            ? std::max(CheckedMul4(static_cast<size_t>(mla_prefill_chunk), static_cast<size_t>(g.num_attention_heads),
                                   static_cast<size_t>(g.kv_lora_rank), sizeof(uint16_t)),
                       CheckedMul4(32u, static_cast<size_t>(g.num_attention_heads),
                                   static_cast<size_t>(g.kv_lora_rank), sizeof(float)))
            : CheckedMul4(static_cast<size_t>(mla_prefill_chunk), static_cast<size_t>(g.num_attention_heads),
                          static_cast<size_t>(g.kv_lora_rank), sizeof(float));
    const size_t molat_bytes =
        CheckedMul4(static_cast<size_t>(mla_prefill_chunk), static_cast<size_t>(g.num_attention_heads),
                    static_cast<size_t>(g.kv_lora_rank), mla_64h_half_io ? sizeof(uint16_t) : sizeof(float));
    const size_t o_mqabs = bump(mqabs_bytes);
    const size_t o_molat = bump(molat_bytes);
    const size_t o_mout = bump(R * static_cast<size_t>(g.MlaVWidth()) * sizeof(float));
    const size_t o_dq = bump(R * static_cast<size_t>(g.IndexerQWidth()) * sizeof(float));
    const size_t o_dw = bump(R * static_cast<size_t>(g.index_n_heads) * sizeof(float));
    const size_t o_dk = bump(R * static_cast<size_t>(g.index_head_dim) * sizeof(float));
    const size_t o_dg = bump(R * static_cast<size_t>(g.index_head_dim) * sizeof(float));
    const size_t o_dto = bump(static_cast<size_t>(g.index_head_dim) * sizeof(float));
    const size_t o_dbs = bump(static_cast<size_t>(kGlm5NextDsaScoreBatch) * max_blocks * sizeof(float));
    // Reserve 4 KiB (>= sizeof(Glm5NextDsaRadixScratch) = 3,088 B) without pulling kernel headers into gpu_state.h.
    const size_t o_drad = bump(4096u);
    const size_t o_dsel = bump(static_cast<size_t>(std::max(max_ctx, g.index_n_heads)) * sizeof(int));
    const size_t o_dns = bump(sizeof(int));
    const size_t o_dselb = bump(static_cast<size_t>(kGlm5NextDsaScoreBatch) *
                                static_cast<size_t>(std::max(1, g.index_topk)) * sizeof(int));
    const size_t o_dnsb = bump(static_cast<size_t>(kGlm5NextDsaScoreBatch) * sizeof(int));
    const size_t o_pos = bump(R * sizeof(int));
    const size_t o_qpos = bump(R * static_cast<size_t>(g.index_n_heads) * sizeof(int));

    const size_t o_rlog = bump(R * static_cast<size_t>(std::max(1, g.n_routed_experts)) * sizeof(float));
    const size_t o_tkid = bump(R * static_cast<size_t>(std::max(1, g.num_experts_per_tok)) * sizeof(int));
    const size_t o_tkw = bump(R * static_cast<size_t>(std::max(1, g.num_experts_per_tok)) * sizeof(float));
    const size_t o_mg = bump(R * max_inter * sizeof(float));
    const size_t o_mu = bump(R * max_inter * sizeof(float));
    const size_t o_mmid = bump(R * max_inter * sizeof(float));
    const size_t o_mxhg = bump(moe_tk * H * sizeof(__half));
    const size_t o_mxhu = bump(moe_tk * H * sizeof(__half));
    const size_t decode_tk = static_cast<size_t>(std::min(max_r, 16)) * static_cast<size_t>(std::max(1, g.num_experts_per_tok));
    moe_fp32_part_tk_cap = std::max(moe_tk / 2u, decode_tk * 2u);
    const size_t o_mpartg = bump(std::max(moe_tk * moe_i * sizeof(__half), decode_tk * 2u * moe_i * sizeof(float)));
    const size_t o_mpartu = bump(std::max(moe_tk * moe_i * sizeof(__half), decode_tk * 2u * moe_i * sizeof(float)));
    const size_t o_mxhd = bump(moe_tk * moe_i * sizeof(__half));
    const size_t o_mpartd = bump(std::max(moe_tk * H * sizeof(__half), decode_tk * 2u * H * sizeof(float)));
    const size_t o_mtor = bump(moe_tk * sizeof(int));
    const size_t o_meor = bump(moe_tk * sizeof(int));
    const size_t o_mrot = bump(moe_tk * sizeof(int));
    const size_t o_mtasks = bump(static_cast<size_t>(kGlm5NextMaxMoeTasks) * sizeof(Glm5NextMoeWmmaTask));
    const size_t o_mtcnts = bump((static_cast<size_t>(kGlm5NextMoeTaskBuckets) + 2u * 512u) * sizeof(int));
    const size_t o_mdedup_b = bump(static_cast<size_t>(kGlm5NextMoeDedupMaxBuckets) * sizeof(Glm5NextMoeDedupBucket));
    const size_t o_mdedup_n = bump(sizeof(int));
    const size_t o_msh = bump(R * H * sizeof(float));
    const size_t o_mcat = bump(R * 2 * H * sizeof(float));
    const size_t o_cw = bump(M * sizeof(float));
    const size_t o_log = bump(static_cast<size_t>(max_logit_rows) * static_cast<size_t>(g.vocab_size) * sizeof(float));

    const size_t xh_packed_elems = std::max(
        CheckedMulBytes(static_cast<size_t>(exl3_r), max_non_vocab_io),
        CheckedMulBytes(R, std::max<size_t>(H, static_cast<size_t>(g.MlaVWidth()))));
    const size_t max_full_mat_elems = std::max({CheckedMulBytes(H, 3u * kw),
                                                CheckedMulBytes(static_cast<size_t>(g.MlaVWidth()), H),
                                                CheckedMulBytes(H, max_inter)});
    // Cap half_copy to 16 MiB (< 32 MiB MALL!) so K=6 strip decoding stays 100% MALL-resident & saves 176 MiB RAM!
    const size_t half_copy_elems =
        (max_r >= 512) ? std::min(kGlm5NextHalfCopyMaxElems, max_full_mat_elems) : 0u;
    const int half_desc_max_items = (half_copy_elems > 0u) ? 8192 : 0;
    const size_t half_desc_bytes =
        (half_desc_max_items > 0) ? (4096u + static_cast<size_t>(half_desc_max_items) * 32u) : 0u;

    const size_t o_exh = bump(static_cast<size_t>(exl3_r) * max_non_vocab_io * sizeof(__half));
    const size_t o_exhp = bump(xh_packed_elems * sizeof(__half));
    const size_t o_ehc = (half_copy_elems > 0u) ? bump(half_copy_elems * sizeof(__half)) : 0u;
    const size_t o_ehd = (half_desc_bytes > 0u) ? bump(half_desc_bytes) : 0u;
    const size_t o_epart = bump(exl3_partial_elems * sizeof(float));
    const size_t o_edone = bump(io_blocks * sizeof(unsigned));

    total_bytes = off;
    try {
      HIP_OK(hipMalloc(&base, total_bytes));
      HIP_OK(hipMemset(base, 0, total_bytes));
      collapse_w = reinterpret_cast<float*>(base + o_cw);
      std::vector<float> cw_host(M, 1.0f / static_cast<float>(M));
      HIP_OK(hipMemcpy(collapse_w, cw_host.data(), M * sizeof(float), hipMemcpyHostToDevice));
    } catch (...) {
      Release();
      throw;
    }

    d_tokens = reinterpret_cast<int*>(base + o_tok);
    d_argmax = reinterpret_cast<int*>(base + o_argmax);
    d_argmax_prob = reinterpret_cast<float*>(base + o_argmax_p);
    streams_a = reinterpret_cast<float*>(base + o_sa);
    streams_b = reinterpret_cast<float*>(base + o_sb);
    h_pre = reinterpret_cast<float*>(base + o_hpre);
    h_post = reinterpret_cast<float*>(base + o_hpost);
    h_res = reinterpret_cast<float*>(base + o_hres);
    mhc_raw_part = reinterpret_cast<float*>(base + o_mhc_p);
    mhc_inv_rms = reinterpret_cast<float*>(base + o_mhc_r);
    sub_in = reinterpret_cast<float*>(base + o_sin);
    sub_norm = reinterpret_cast<float*>(base + o_snorm);
    sub_out = reinterpret_cast<float*>(base + o_sout);
    prev_last_hidden = reinterpret_cast<float*>(base + o_plh);
    mtp_trunk_h = reinterpret_cast<float*>(base + o_mtph);
    mtp_draft_h = reinterpret_cast<float*>(base + o_mtpdh);

    kda_qkv = reinterpret_cast<float*>(base + o_kqkv);
    kda_qkv_conv = reinterpret_cast<float*>(base + o_kqkv_c);
    kda_fa = reinterpret_cast<float*>(base + o_kfa);
    kda_f = reinterpret_cast<float*>(base + o_kf);
    kda_ga = reinterpret_cast<float*>(base + o_kga);
    kda_g = reinterpret_cast<float*>(base + o_kg);
    kda_beta = reinterpret_cast<float*>(base + o_kb);
    kda_log_decay = reinterpret_cast<float*>(base + o_kld);
    kda_attn_out = reinterpret_cast<float*>(base + o_kout);

    mla_q_lora = reinterpret_cast<float*>(base + o_mq_lo);
    mla_q = reinterpret_cast<float*>(base + o_mq);
    mla_c_kv = reinterpret_cast<float*>(base + o_mckv);
    mla_q_abs = reinterpret_cast<float*>(base + o_mqabs);
    mla_o_lat = reinterpret_cast<float*>(base + o_molat);
    mla_attn_out = reinterpret_cast<float*>(base + o_mout);
    dsa_q_idx = reinterpret_cast<float*>(base + o_dq);
    dsa_weights = reinterpret_cast<float*>(base + o_dw);
    dsa_k_tmp = reinterpret_cast<float*>(base + o_dk);
    dsa_gate_tmp = reinterpret_cast<float*>(base + o_dg);
    dsa_tail_override = reinterpret_cast<float*>(base + o_dto);
    dsa_block_scores = reinterpret_cast<float*>(base + o_dbs);
    dsa_score_stride = max_blocks;
    dsa_radix = reinterpret_cast<Glm5NextDsaRadixScratch*>(base + o_drad);
    dsa_sel_indices = reinterpret_cast<int*>(base + o_dsel);
    dsa_n_sel = reinterpret_cast<int*>(base + o_dns);
    dsa_sel_indices_batch = reinterpret_cast<int*>(base + o_dselb);
    dsa_n_sel_batch = reinterpret_cast<int*>(base + o_dnsb);
    d_positions = reinterpret_cast<int*>(base + o_pos);
    d_qpos = reinterpret_cast<int*>(base + o_qpos);

    router_logits = reinterpret_cast<float*>(base + o_rlog);
    topk_ids = reinterpret_cast<int*>(base + o_tkid);
    topk_weights = reinterpret_cast<float*>(base + o_tkw);
    mlp_g = reinterpret_cast<float*>(base + o_mg);
    mlp_u = reinterpret_cast<float*>(base + o_mu);
    mlp_mid = reinterpret_cast<float*>(base + o_mmid);
    moe_xh_g = reinterpret_cast<__half*>(base + o_mxhg);
    moe_xh_u = reinterpret_cast<__half*>(base + o_mxhu);
    moe_part_g = reinterpret_cast<float*>(base + o_mpartg);
    moe_part_u = reinterpret_cast<float*>(base + o_mpartu);
    moe_part_g_h = reinterpret_cast<__half*>(base + o_mpartg);
    moe_part_u_h = reinterpret_cast<__half*>(base + o_mpartu);
    moe_xh_d = reinterpret_cast<__half*>(base + o_mxhd);
    moe_part_d = reinterpret_cast<float*>(base + o_mpartd);
    moe_part_d_h = reinterpret_cast<__half*>(base + o_mpartd);
    moe_tok_of_row = reinterpret_cast<int*>(base + o_mtor);
    moe_exp_of_row = reinterpret_cast<int*>(base + o_meor);
    moe_row_of_tk = reinterpret_cast<int*>(base + o_mrot);
    moe_tasks = reinterpret_cast<Glm5NextMoeWmmaTask*>(base + o_mtasks);
    moe_task_counts = reinterpret_cast<int*>(base + o_mtcnts);
    moe_dedup_buckets = reinterpret_cast<Glm5NextMoeDedupBucket*>(base + o_mdedup_b);
    moe_dedup_count = reinterpret_cast<int*>(base + o_mdedup_n);
    moe_shared_out = reinterpret_cast<float*>(base + o_msh);
    mtp_cat = reinterpret_cast<float*>(base + o_mcat);
    logits = reinterpret_cast<float*>(base + o_log);

    exl3.max_io = max_io;
    exl3.max_in_io = max_non_vocab_io;
    exl3.partial_elems = exl3_partial_elems;
    exl3.xh_packed_elems = xh_packed_elems;
    exl3.half_copy_elems = half_copy_elems;
    exl3.exl3_r = exl3_r;
    exl3.half_desc_max_items = half_desc_max_items;
    exl3.xh = reinterpret_cast<__half*>(base + o_exh);
    exl3.xh_packed = reinterpret_cast<__half*>(base + o_exhp);
    exl3.half_copy = (half_copy_elems > 0u) ? reinterpret_cast<__half*>(base + o_ehc) : nullptr;
    exl3.half_desc = (half_desc_bytes > 0u) ? reinterpret_cast<void*>(base + o_ehd) : nullptr;
    exl3.partial = reinterpret_cast<float*>(base + o_epart);
    exl3.done = reinterpret_cast<unsigned*>(base + o_edone);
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
