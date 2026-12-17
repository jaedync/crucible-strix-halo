// Exact pure-host reference forward engine for deepseek_v41 (DeepseekV41ForCausalLM).
// Matches deepseek-ai/DeepSeek-V4.1-Flash-1214/inference/{model.py,engram.py,kernel.py} across both
// multi-token prefill and incremental autoregressive decode. Zero HIP dependency.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../exl3/host_exl3.h"
#include "engram_reader.h"
#include "pack_reader.h"

namespace crucible::deepseekv41 {

inline float RoundBf16(float x) noexcept {
  return crucible::exl3_host::Bf16BitsToF32(crucible::exl3_host::F32ToBf16Bits(x));
}

inline void RmsNormBf16(const float* x, const float* w, int d, float eps, float* y) noexcept {
  double sum_sq = 0.0;
  for (int i = 0; i < d; ++i) sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  const float rstd = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(d)) + eps);
  for (int i = 0; i < d; ++i) y[i] = RoundBf16(x[i] * rstd * w[i]);
}

// Precomputes complex rotary table [seqlen, dim/2] as (cos, sin) pairs (matches precompute_freqs_cis).
struct RopeTable {
  int dim = 0;
  int max_len = 0;
  std::vector<float> cos_v;
  std::vector<float> sin_v;
};

inline std::vector<double> ComputeRopeFreqs(int dim, int original_seq_len, float base, float factor, float beta_fast,
                                            float beta_slow) {
  const int half = dim / 2;
  std::vector<double> freqs(static_cast<size_t>(half));
  for (int i = 0; i < half; ++i) {
    freqs[static_cast<size_t>(i)] = 1.0 / std::pow(static_cast<double>(base), static_cast<double>(2 * i) / dim);
  }
  if (original_seq_len > 0) {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    auto corrected_dim = [&](double rotations) -> double {
      return static_cast<double>(dim) * std::log(static_cast<double>(original_seq_len) / (rotations * kTwoPi)) /
             (2.0 * std::log(static_cast<double>(base)));
    };
    const int low = std::max(static_cast<int>(std::floor(corrected_dim(beta_fast))), 0);
    const int high = std::min(static_cast<int>(std::ceil(corrected_dim(beta_slow))), dim - 1);
    const double denom = std::max(static_cast<double>(high - low), 1e-3);
    for (int i = 0; i < half; ++i) {
      const double ramp = std::clamp((static_cast<double>(i) - static_cast<double>(low)) / denom, 0.0, 1.0);
      const double smooth = 1.0 - ramp;
      freqs[static_cast<size_t>(i)] =
          (freqs[static_cast<size_t>(i)] / static_cast<double>(factor)) * (1.0 - smooth) +
          freqs[static_cast<size_t>(i)] * smooth;
    }
  }
  return freqs;
}

inline RopeTable PrecomputeRopeTable(int dim, int max_len, int original_seq_len, float base, float factor,
                                     float beta_fast, float beta_slow) {
  RopeTable tbl;
  tbl.dim = dim;
  tbl.max_len = max_len;
  const int half = dim / 2;
  const std::vector<double> freqs = ComputeRopeFreqs(dim, original_seq_len, base, factor, beta_fast, beta_slow);
  tbl.cos_v.resize(static_cast<size_t>(max_len) * static_cast<size_t>(half));
  tbl.sin_v.resize(static_cast<size_t>(max_len) * static_cast<size_t>(half));
  for (int p = 0; p < max_len; ++p) {
    for (int i = 0; i < half; ++i) {
      const double angle = static_cast<double>(p) * freqs[static_cast<size_t>(i)];
      tbl.cos_v[static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)] =
          static_cast<float>(std::cos(angle));
      tbl.sin_v[static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)] =
          static_cast<float>(std::sin(angle));
    }
  }
  return tbl;
}

// Adjacent-pair complex rotation on `x[0..dim-1]` at `pos` (matches apply_rotary_emb, forward or inverse).
inline void ApplyRopeAdjacentInplace(float* x, int dim, const RopeTable& tbl, int pos, bool inverse,
                                     bool round_bf16 = true) noexcept {
  const int half = dim / 2;
  const float* c = tbl.cos_v.data() + static_cast<size_t>(pos) * static_cast<size_t>(half);
  const float* s = tbl.sin_v.data() + static_cast<size_t>(pos) * static_cast<size_t>(half);
  for (int i = 0; i < half; ++i) {
    const float xr = x[2 * i];
    const float xi = x[2 * i + 1];
    const float cv = c[i];
    const float sv = inverse ? -s[i] : s[i];
    const float yr = xr * cv - xi * sv;
    const float yi = xr * sv + xi * cv;
    x[2 * i] = round_bf16 ? RoundBf16(yr) : yr;
    x[2 * i + 1] = round_bf16 ? RoundBf16(yi) : yi;
  }
}

// Exact hc_split_sinkhorn from ds1214/inference/kernel.py.
inline void HcSplitSinkhorn(const float* mixes, const float* hc_scale, const float* hc_base, int hc, int sinkhorn_iters,
                            float eps, float* pre, float* post, float* comb) noexcept {
  auto sigmoid = [](float v) noexcept -> float { return 1.0f / (1.0f + std::exp(-v)); };
  for (int j = 0; j < hc; ++j) {
    pre[j] = sigmoid(mixes[j] * hc_scale[0] + hc_base[j]) + eps;
    post[j] = 2.0f * sigmoid(mixes[j + hc] * hc_scale[1] + hc_base[j + hc]);
  }
  for (int j = 0; j < hc; ++j) {
    for (int k = 0; k < hc; ++k) {
      comb[j * hc + k] = mixes[j * hc + k + 2 * hc] * hc_scale[2] + hc_base[j * hc + k + 2 * hc];
    }
  }
  // Step 0: row softmax + eps, then col normalize with + eps.
  for (int j = 0; j < hc; ++j) {
    float rmax = comb[j * hc];
    for (int k = 1; k < hc; ++k) rmax = std::max(rmax, comb[j * hc + k]);
    float rsum = 0.0f;
    for (int k = 0; k < hc; ++k) {
      comb[j * hc + k] = std::exp(comb[j * hc + k] - rmax);
      rsum += comb[j * hc + k];
    }
    for (int k = 0; k < hc; ++k) comb[j * hc + k] = comb[j * hc + k] / rsum + eps;
  }
  for (int k = 0; k < hc; ++k) {
    float csum = 0.0f;
    for (int j = 0; j < hc; ++j) csum += comb[j * hc + k];
    for (int j = 0; j < hc; ++j) comb[j * hc + k] /= (csum + eps);
  }
  // Remaining sinkhorn_iters - 1 alternating row and col normalizations.
  for (int it = 0; it < sinkhorn_iters - 1; ++it) {
    for (int j = 0; j < hc; ++j) {
      float rsum = 0.0f;
      for (int k = 0; k < hc; ++k) rsum += comb[j * hc + k];
      for (int k = 0; k < hc; ++k) comb[j * hc + k] /= (rsum + eps);
    }
    for (int k = 0; k < hc; ++k) {
      float csum = 0.0f;
      for (int j = 0; j < hc; ++j) csum += comb[j * hc + k];
      for (int j = 0; j < hc; ++j) comb[j * hc + k] /= (csum + eps);
    }
  }
}

inline void HcMixes(const float* x_streams, const float* hc_fn, const float* hc_scale, const float* hc_base, int hc,
                    int dim, int sinkhorn_iters, float hc_eps, float norm_eps, float* pre, float* post,
                    float* comb) noexcept {
  const int flat = hc * dim;
  double sum_sq = 0.0;
  for (int i = 0; i < flat; ++i) sum_sq += static_cast<double>(x_streams[i]) * static_cast<double>(x_streams[i]);
  const float rsqrt = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(flat)) + norm_eps);
  const int mix_hc = (2 + hc) * hc;
  std::vector<float> mixes(static_cast<size_t>(mix_hc), 0.0f);
  for (int m = 0; m < mix_hc; ++m) {
    const float* row = hc_fn + static_cast<size_t>(m) * static_cast<size_t>(flat);
    double acc = 0.0;
    for (int i = 0; i < flat; ++i) acc += static_cast<double>(x_streams[i]) * static_cast<double>(row[i]);
    mixes[static_cast<size_t>(m)] = static_cast<float>(acc) * rsqrt;
  }
  HcSplitSinkhorn(mixes.data(), hc_scale, hc_base, hc, sinkhorn_iters, hc_eps, pre, post, comb);
}

inline void HcPre(const float* x_streams, const float* pre_mix, int hc, int dim, float* out) noexcept {
  for (int d = 0; d < dim; ++d) {
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) acc += pre_mix[c] * x_streams[c * dim + d];
    out[d] = RoundBf16(acc);
  }
}

// Note: matches model.py line 967: y[k, d] = post[k] * x[d] + sum_j comb[j, k] * residual[j, d].
inline void HcPost(const float* sublayer_x, const float* residual_streams, const float* post, const float* comb, int hc,
                   int dim, float* out_streams) noexcept {
  for (int k = 0; k < hc; ++k) {
    for (int d = 0; d < dim; ++d) {
      float acc = post[k] * sublayer_x[d];
      for (int j = 0; j < hc; ++j) acc += comb[j * hc + k] * residual_streams[j * dim + d];
      out_streams[k * dim + d] = RoundBf16(acc);
    }
  }
}

// Level-1 block candidate selector (matches model.py::select_candidate_blocks).
inline std::vector<uint8_t> SelectCandidateBlocks(const std::vector<float>& logits, int compress_len, int topk_blocks,
                                                  int block_size) {
  const int width = static_cast<int>(logits.size());
  std::vector<uint8_t> keep_pos(static_cast<size_t>(width), 0);
  if (width == 0 || compress_len <= 0 || topk_blocks <= 0 || block_size <= 0) return keep_pos;

  const size_t w_sz = static_cast<size_t>(width);
  const size_t bs_sz = static_cast<size_t>(block_size);
  const size_t num_blocks = (w_sz + bs_sz - 1u) / bs_sz;
  std::vector<float> bscores(num_blocks, -std::numeric_limits<float>::infinity());
  for (size_t b = 0; b < num_blocks; ++b) {
    float best = -std::numeric_limits<float>::infinity();
    const size_t p0 = b * bs_sz;
    const size_t p1 = std::min(w_sz, p0 + bs_sz);
    for (size_t p = p0; p < p1; ++p) best = std::max(best, logits[p]);
    bscores[b] = best;
  }
  const size_t last = static_cast<size_t>(compress_len - 1) / bs_sz;
  if (last < num_blocks) {
    bscores[last] = std::numeric_limits<float>::infinity();
  }
  std::vector<int> order(num_blocks);
  std::iota(order.begin(), order.end(), 0);
  const size_t k = std::min(static_cast<size_t>(topk_blocks), num_blocks);
  std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(), [&](int a, int b) {
    const float sa = bscores[static_cast<size_t>(a)];
    const float sb = bscores[static_cast<size_t>(b)];
    if (sa != sb) return sa > sb;
    return a < b;
  });
  for (size_t i = 0; i < k; ++i) {
    const int blk = order[i];
    if (bscores[static_cast<size_t>(blk)] > -std::numeric_limits<float>::infinity()) {
      const size_t p0 = static_cast<size_t>(blk) * bs_sz;
      const size_t p1 = std::min(w_sz, p0 + bs_sz);
      for (size_t p = p0; p < p1; ++p) keep_pos[p] = 1;
    }
  }
  return keep_pos;
}

// Sparse multi-head attention with attn_sink and -1e30 finite lower bound (matches kernel.py::sparse_attn_kernel).
inline void SparseAttnToken(const float* q, const float* kv_bank, const float* attn_sink, const int* topk_idxs,
                            int n_topk, int n_heads, int head_dim, float scale, float* out) noexcept {
  for (int h = 0; h < n_heads; ++h) {
    const float* qh = q + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    float max_s = -1e30f;
    std::vector<float> scores(static_cast<size_t>(n_topk), -std::numeric_limits<float>::infinity());
    for (int t = 0; t < n_topk; ++t) {
      const int idx = topk_idxs[t];
      if (idx < 0) continue;
      const float* kv = kv_bank + static_cast<size_t>(idx) * static_cast<size_t>(head_dim);
      float dot = 0.0f;
      for (int d = 0; d < head_dim; ++d) dot += qh[d] * kv[d];
      const float sc = dot * scale;
      scores[static_cast<size_t>(t)] = sc;
      if (sc > max_s) max_s = sc;
    }
    float sum_exp = 0.0f;
    std::vector<float> acc_o(static_cast<size_t>(head_dim), 0.0f);
    for (int t = 0; t < n_topk; ++t) {
      const int idx = topk_idxs[t];
      if (idx < 0) continue;
      const float w = std::exp(scores[static_cast<size_t>(t)] - max_s);
      sum_exp += w;
      const float w_bf16 = RoundBf16(w);
      const float* kv = kv_bank + static_cast<size_t>(idx) * static_cast<size_t>(head_dim);
      for (int d = 0; d < head_dim; ++d) acc_o[static_cast<size_t>(d)] += w_bf16 * kv[d];
    }
    sum_exp += std::exp(attn_sink[h] - max_s);
    float* oh = out + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    for (int d = 0; d < head_dim; ++d) oh[d] = RoundBf16(acc_o[static_cast<size_t>(d)] / sum_exp);
  }
}

struct DeepseekV41CpuState {
  int pos = 0;
  int max_seq_len = 0;
  bool decoder_window_valid = true;
  // Per-layer sliding window ring buffer: [n_layers][window_size * head_dim]
  std::vector<std::vector<float>> window_kv_cache;
  // Per kv_source compressed KV cache: [n_kv_sources][(max_seq_len / ratio) * head_dim]
  std::vector<std::vector<float>> compress_kv_cache;
  // Per kv_source indexer K cache: [n_kv_sources][(max_seq_len / ratio) * index_head_dim]
  std::vector<std::vector<float>> index_k_cache;
  // Per kv_source partial-group compressor buffers: [n_kv_sources][ratio * head_dim]
  std::vector<std::vector<float>> comp_kv_state;
  std::vector<std::vector<float>> comp_score_state;
  EngramHashState engram_hash;

  void Init(const DeepseekV41Config& cfg, int max_len, const std::vector<int>& engram_token_map = {}) {
    pos = 0;
    max_seq_len = max_len;
    decoder_window_valid = true;
    const DeepseekV41Geometry& g = cfg.geom;
    window_kv_cache.assign(static_cast<size_t>(g.num_hidden_layers),
                           std::vector<float>(static_cast<size_t>(g.sliding_window) * static_cast<size_t>(g.head_dim), 0.0f));
    const size_t n_src = cfg.kv_source_layer_ids.size();
    compress_kv_cache.resize(n_src);
    index_k_cache.resize(n_src);
    comp_kv_state.resize(n_src);
    comp_score_state.resize(n_src);
    for (size_t s = 0; s < n_src; ++s) {
      const int r = cfg.CompressRatio(cfg.kv_source_layer_ids[s]);
      const size_t cslots = static_cast<size_t>(std::max(1, max_len / std::max(1, r)));
      compress_kv_cache[s].assign(cslots * static_cast<size_t>(g.head_dim), 0.0f);
      index_k_cache[s].assign(cslots * static_cast<size_t>(g.index_head_dim), 0.0f);
      if (r > 1) {
        comp_kv_state[s].assign(static_cast<size_t>(r) * static_cast<size_t>(g.head_dim), 0.0f);
        comp_score_state[s].assign(static_cast<size_t>(r) * static_cast<size_t>(g.head_dim),
                                   -std::numeric_limits<float>::infinity());
      } else {
        comp_kv_state[s].clear();
        comp_score_state[s].clear();
      }
    }
    engram_hash.Init(cfg, engram_token_map);
  }

  void Reset() {
    pos = 0;
    decoder_window_valid = true;
    for (auto& v : window_kv_cache) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : compress_kv_cache) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : index_k_cache) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : comp_kv_state) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : comp_score_state) std::fill(v.begin(), v.end(), -std::numeric_limits<float>::infinity());
    engram_hash.Reset();
  }

  // Per-step rollback trace captured during a multi-token verify pass so rejecting after `keep_steps`
  // restores exact post-step sliding-window rings, compressor partial states, and Engram cache with zero replay.
  struct VerifyStepTrace {
    int saved_pos = 0;
    int steps = 0;
    std::vector<std::vector<float>> init_window_kv;               // [n_layers][W * HD]
    std::vector<std::vector<float>> init_comp_kv;                 // [n_kv_src][ratio * HD]
    std::vector<std::vector<float>> init_comp_sc;                 // [n_kv_src][ratio * HD]
    std::vector<std::vector<std::vector<float>>> step_win_write;  // [n_layers][steps][HD]
    std::vector<std::vector<std::vector<float>>> step_comp_kv;    // [n_kv_src][steps][ratio * HD]
    std::vector<std::vector<std::vector<float>>> step_comp_sc;    // [n_kv_src][steps][ratio * HD]
    EngramHashState::History saved_engram_cache;
    EngramHashState::History post_engram_cache;
  };

  void RestoreVerifyStep(const VerifyStepTrace& tr, int keep_steps, const DeepseekV41Config& cfg) {
    if (keep_steps < 0 || keep_steps > tr.steps) {
      throw std::out_of_range("deepseek_v41 cpu_ref: RestoreVerifyStep keep_steps out of range");
    }
    const DeepseekV41Geometry& g = cfg.geom;
    const int W = g.sliding_window;
    const int HD = g.head_dim;
    pos = tr.saved_pos + keep_steps;
    window_kv_cache = tr.init_window_kv;
    for (int layer_idx = 0; layer_idx < g.num_hidden_layers; ++layer_idx) {
      float* ring = window_kv_cache[static_cast<size_t>(layer_idx)].data();
      for (int s = 0; s < keep_steps; ++s) {
        const int slot = (tr.saved_pos + s) % W;
        std::memcpy(ring + static_cast<size_t>(slot * HD),
                    tr.step_win_write[static_cast<size_t>(layer_idx)][static_cast<size_t>(s)].data(),
                    static_cast<size_t>(HD) * sizeof(float));
      }
    }
    for (size_t src_i = 0; src_i < cfg.kv_source_layer_ids.size(); ++src_i) {
      const int r = cfg.CompressRatio(cfg.kv_source_layer_ids[src_i]);
      if (r > 1) {
        if (keep_steps == 0) {
          comp_kv_state[src_i] = tr.init_comp_kv[src_i];
          comp_score_state[src_i] = tr.init_comp_sc[src_i];
        } else {
          comp_kv_state[src_i] = tr.step_comp_kv[src_i][static_cast<size_t>(keep_steps - 1)];
          comp_score_state[src_i] = tr.step_comp_sc[src_i][static_cast<size_t>(keep_steps - 1)];
        }
      }
      const int keep_comp = pos / std::max(1, r);
      const int end_comp = (tr.saved_pos + tr.steps) / std::max(1, r);
      for (int c = keep_comp; c < end_comp; ++c) {
        std::fill_n(compress_kv_cache[src_i].data() + static_cast<size_t>(c * HD), HD, 0.0f);
        std::fill_n(index_k_cache[src_i].data() + static_cast<size_t>(c * g.index_head_dim), g.index_head_dim, 0.0f);
      }
    }
    if (keep_steps == 0) {
      engram_hash.RestoreCache(tr.saved_engram_cache);
    } else {
      engram_hash.RestoreCache(tr.post_engram_cache);
      engram_hash.Truncate(static_cast<size_t>(pos));
    }
  }
};

struct Dsv41HostBatchSlot {
  DeepseekV41CpuState* state = nullptr;
  std::vector<int> input_ids;
  Dsv41MoeRoute moe_route{};
  std::vector<float>* out_dspark_taps = nullptr;
  DeepseekV41CpuState::VerifyStepTrace* out_trace = nullptr;
};

class DeepseekV41CpuModel {
 public:
  explicit DeepseekV41CpuModel(DeepseekV41HostWeights weights, int max_seq_len = 0, bool simulate_act_quant = true)
      : w_(std::move(weights)), simulate_act_quant_(simulate_act_quant) {
    const DeepseekV41Geometry& g = w_.cfg.geom;
    max_seq_len_ = (max_seq_len > 0) ? max_seq_len : std::min(g.max_position_embeddings, 4096);
    rope_sliding_ = PrecomputeRopeTable(g.qk_rope_head_dim, max_seq_len_, 0, g.rope_theta, g.rope_factor, g.beta_fast,
                                        g.beta_slow);
    rope_compress_ = PrecomputeRopeTable(g.qk_rope_head_dim, max_seq_len_, g.original_max_position_embeddings,
                                         g.compress_rope_theta, g.rope_factor, g.beta_fast, g.beta_slow);
  }

  const DeepseekV41Config& Config() const noexcept { return w_.cfg; }
  const DeepseekV41HostWeights& Weights() const noexcept { return w_; }
  int MaxSeqLen() const noexcept { return max_seq_len_; }

  DeepseekV41CpuState CreateState() const {
    DeepseekV41CpuState st;
    st.Init(w_.cfg, max_seq_len_, w_.engram_token_map);
    return st;
  }

  // Runs prefill (seqlen >= 1) or single-token decode (seqlen == 1) starting at st.pos, updates st in place,
  // and returns FP32 logits for the last token (`[vocab_size]`) or all tokens (`[seqlen * vocab_size]`).
  // Optional `out_dspark_taps` captures [seqlen, n_taps * hidden_size] mean-stream taps at dspark_target_layer_ids.
  // Optional `out_trace` captures per-step window & compressor states for zero-replay lossless speculative rollback.
  // Optional `override_rows` and `override_embeds` replace token embeddings at the specified local row indices
  // before 4-stream HC expansion (used for multimodal image spans: IMAGE_START / IMAGE / IMAGE_NEW_LINE / IMAGE_END).
  std::vector<float> Forward(const std::vector<int>& input_ids, DeepseekV41CpuState& st, bool full_logits = false,
                             const std::vector<uint8_t>* image_mask = nullptr,
                             std::vector<float>* out_dspark_taps = nullptr,
                             DeepseekV41CpuState::VerifyStepTrace* out_trace = nullptr,
                             Dsv41MoeRoute moe_route = {},
                             const std::vector<int>* override_rows = nullptr,
                             const std::vector<float>* override_embeds = nullptr) const {
    const DeepseekV41Geometry& g = w_.cfg.geom;
    const int seqlen = static_cast<int>(input_ids.size());
    if (seqlen <= 0) throw std::invalid_argument("deepseek_v41 cpu_ref: empty input_ids");
    if (moe_route.top_k < 0 || moe_route.top_k > g.MaxRouteK()) {
      throw std::invalid_argument("deepseek_v41 cpu_ref: moe_route top_k out of range");
    }
    const Dsv41MoeRoute eff_route = g.ResolveMoeRoute(moe_route);
    if (image_mask != nullptr && image_mask->size() < input_ids.size()) {
      throw std::invalid_argument("deepseek_v41 cpu_ref: image_mask shorter than input_ids");
    }
    if ((override_rows == nullptr) != (override_embeds == nullptr)) {
      throw std::invalid_argument("deepseek_v41 cpu_ref: override_rows and override_embeds must both be set or null");
    }
    if (override_rows != nullptr &&
        override_embeds->size() != override_rows->size() * static_cast<size_t>(g.hidden_size)) {
      throw std::invalid_argument("deepseek_v41 cpu_ref: override_embeds size mismatch");
    }
    const int start_pos = st.pos;
    const int end_pos = start_pos + seqlen;
    if (end_pos > st.max_seq_len || end_pos > max_seq_len_) {
      throw std::out_of_range("deepseek_v41 cpu_ref: sequence exceeds max_seq_len");
    }

    if (out_trace != nullptr) {
      out_trace->saved_pos = start_pos;
      out_trace->steps = seqlen;
      out_trace->init_window_kv = st.window_kv_cache;
      out_trace->init_comp_kv = st.comp_kv_state;
      out_trace->init_comp_sc = st.comp_score_state;
      out_trace->step_win_write.assign(static_cast<size_t>(g.num_hidden_layers),
                                       std::vector<std::vector<float>>(static_cast<size_t>(seqlen)));
      const size_t n_src = w_.cfg.kv_source_layer_ids.size();
      out_trace->step_comp_kv.assign(n_src, std::vector<std::vector<float>>(static_cast<size_t>(seqlen)));
      out_trace->step_comp_sc.assign(n_src, std::vector<std::vector<float>>(static_cast<size_t>(seqlen)));
      out_trace->saved_engram_cache = st.engram_hash.Cache();
    }

    // 1. Engram n-gram hash IDs.
    std::vector<uint8_t> engram_mask;
    const std::vector<uint8_t>* engram_mask_ptr = nullptr;
    if (image_mask != nullptr) {
      engram_mask.resize(static_cast<size_t>(seqlen));
      for (int t = 0; t < seqlen; ++t) engram_mask[static_cast<size_t>(t)] = (*image_mask)[static_cast<size_t>(t)] ? 0 : 1;
      engram_mask_ptr = &engram_mask;
    }
    const std::vector<int64_t> engram_hashes =
        !w_.cfg.engram_layer_ids.empty() ? st.engram_hash.ComputeHashes(input_ids, start_pos, engram_mask_ptr)
                                         : std::vector<int64_t>{};
    if (out_trace != nullptr) {
      out_trace->post_engram_cache = st.engram_hash.Cache();
    }

    const int n_dspark_taps = static_cast<int>(w_.cfg.dspark_target_layer_ids.size());
    if (out_dspark_taps != nullptr) {
      out_dspark_taps->assign(static_cast<size_t>(seqlen) * static_cast<size_t>(std::max(1, n_dspark_taps) * g.hidden_size),
                              0.0f);
    }

    // 2. Token embedding + expand to hc_mult streams [seqlen, hc_mult, dim].
    const int H = g.hidden_size;
    const int HC = g.hc_mult;
    std::vector<float> h(static_cast<size_t>(seqlen) * static_cast<size_t>(HC) * static_cast<size_t>(H), 0.0f);
    for (int t = 0; t < seqlen; ++t) {
      const int tok = input_ids[static_cast<size_t>(t)];
      if (tok < 0 || tok >= g.vocab_size) throw std::out_of_range("deepseek_v41 cpu_ref: token id out of vocab range");
      const float* emb = w_.embed_f32.data() + static_cast<size_t>(tok) * static_cast<size_t>(H);
      for (int c = 0; c < HC; ++c) {
        float* dst = h.data() + (static_cast<size_t>(t) * static_cast<size_t>(HC) + static_cast<size_t>(c)) * static_cast<size_t>(H);
        for (int d = 0; d < H; ++d) dst[d] = RoundBf16(emb[d]);
      }
    }
    if (override_rows != nullptr) {
      for (size_t i = 0; i < override_rows->size(); ++i) {
        const int row = (*override_rows)[i];
        if (row < 0 || row >= seqlen) {
          throw std::out_of_range("deepseek_v41 cpu_ref: override row out of range");
        }
        const float* src = override_embeds->data() + i * static_cast<size_t>(H);
        for (int c = 0; c < HC; ++c) {
          float* dst =
              h.data() + (static_cast<size_t>(row) * static_cast<size_t>(HC) + static_cast<size_t>(c)) * static_cast<size_t>(H);
          for (int d = 0; d < H; ++d) dst[d] = RoundBf16(src[d]);
        }
      }
    }

    // 3. Initial one-hot pre_mix [seqlen, hc_mult].
    std::vector<float> pre_mix(static_cast<size_t>(seqlen) * static_cast<size_t>(HC), 0.0f);
    for (int t = 0; t < seqlen; ++t) pre_mix[static_cast<size_t>(t) * static_cast<size_t>(HC)] = 1.0f;

    // Cross-layer shared attention runtime (matching SharedAttentionRuntime in model.py).
    int shared_kv_src_slot = -1;
    std::vector<std::vector<int>> shared_topk_idxs(static_cast<size_t>(seqlen));
    std::vector<std::vector<uint8_t>> shared_candidates(static_cast<size_t>(seqlen));

    // Scratch buffers reused across layers.
    std::vector<float> attn_pre(static_cast<size_t>(seqlen) * static_cast<size_t>(HC));
    std::vector<float> attn_post(static_cast<size_t>(seqlen) * static_cast<size_t>(HC));
    std::vector<float> attn_comb(static_cast<size_t>(seqlen) * static_cast<size_t>(HC * HC));
    std::vector<float> ffn_pre(static_cast<size_t>(seqlen) * static_cast<size_t>(HC));
    std::vector<float> ffn_post(static_cast<size_t>(seqlen) * static_cast<size_t>(HC));
    std::vector<float> ffn_comb(static_cast<size_t>(seqlen) * static_cast<size_t>(HC * HC));
    std::vector<float> sub_in(static_cast<size_t>(seqlen) * static_cast<size_t>(H));
    std::vector<float> sub_out(static_cast<size_t>(seqlen) * static_cast<size_t>(H));
    std::vector<float> next_h(h.size());

    for (int l = 0; l < g.num_hidden_layers; ++l) {
      const HostLayer& layer = w_.layers[static_cast<size_t>(l)];

      // 3a. Engram lookup + gated residual injection before Block.forward.
      if (layer.has_engram) {
        RunEngramLayer(layer, engram_hashes, seqlen, engram_mask_ptr, h);
      }

      // 3a-bis. Capture stream-mean tap h.mean(dim=2) before target layers for DSpark drafter.
      if (out_dspark_taps != nullptr) {
        for (int ti = 0; ti < n_dspark_taps; ++ti) {
          if (w_.cfg.dspark_target_layer_ids[static_cast<size_t>(ti)] == l) {
            const float inv_hc = 1.0f / static_cast<float>(HC);
            for (int t = 0; t < seqlen; ++t) {
              const float* ht = h.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * H);
              float* dst_tap = out_dspark_taps->data() +
                               (static_cast<size_t>(t) * static_cast<size_t>(n_dspark_taps) + static_cast<size_t>(ti)) *
                                   static_cast<size_t>(H);
              for (int d = 0; d < H; ++d) {
                float acc = 0.0f;
                for (int c = 0; c < HC; ++c) acc += ht[static_cast<size_t>(c * H + d)];
                dst_tap[d] = RoundBf16(acc * inv_hc);
              }
            }
          }
        }
      }

      // 3b. Attention sub-block (shifted HC: uses incoming pre_mix, computes attn_pre for FFN).
      for (int t = 0; t < seqlen; ++t) {
        const float* ht = h.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * H);
        HcMixes(ht, layer.hc_attn_fn.data(), layer.hc_attn_scale.data(), layer.hc_attn_base.data(), HC, H,
                g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps,
                attn_pre.data() + static_cast<size_t>(t) * static_cast<size_t>(HC),
                attn_post.data() + static_cast<size_t>(t) * static_cast<size_t>(HC),
                attn_comb.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * HC));
        float* x_t = sub_in.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
        HcPre(ht, pre_mix.data() + static_cast<size_t>(t) * static_cast<size_t>(HC), HC, H, x_t);
        RmsNormBf16(x_t, layer.attn_norm.data(), H, g.rms_norm_eps, x_t);
      }
      RunAttentionLayer(layer, sub_in, start_pos, seqlen, st, shared_kv_src_slot, shared_topk_idxs, shared_candidates,
                        sub_out, out_trace);
      for (int t = 0; t < seqlen; ++t) {
        HcPost(sub_out.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
               h.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * H),
               attn_post.data() + static_cast<size_t>(t) * static_cast<size_t>(HC),
               attn_comb.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * HC), HC, H,
               next_h.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * H));
      }
      h.swap(next_h);

      // 3c. MoE FFN sub-block (uses attn_pre, computes ffn_pre for next layer / final collapse).
      for (int t = 0; t < seqlen; ++t) {
        const float* ht = h.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * H);
        HcMixes(ht, layer.hc_ffn_fn.data(), layer.hc_ffn_scale.data(), layer.hc_ffn_base.data(), HC, H,
                g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps,
                ffn_pre.data() + static_cast<size_t>(t) * static_cast<size_t>(HC),
                ffn_post.data() + static_cast<size_t>(t) * static_cast<size_t>(HC),
                ffn_comb.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * HC));
        float* x_t = sub_in.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
        HcPre(ht, attn_pre.data() + static_cast<size_t>(t) * static_cast<size_t>(HC), HC, H, x_t);
        RmsNormBf16(x_t, layer.ffn_norm.data(), H, g.rms_norm_eps, x_t);
      }
      RunMoeLayer(layer, sub_in, seqlen, image_mask, eff_route, sub_out);
      for (int t = 0; t < seqlen; ++t) {
        HcPost(sub_out.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
               h.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * H),
               ffn_post.data() + static_cast<size_t>(t) * static_cast<size_t>(HC),
               ffn_comb.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * HC), HC, H,
               next_h.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * H));
      }
      h.swap(next_h);
      pre_mix.swap(ffn_pre);
    }

    st.pos = end_pos;

    // 4. Final collapse with last layer's ffn_pre -> norm -> head (FP32 logits).
    const int out_rows = full_logits ? seqlen : 1;
    const int t0 = full_logits ? 0 : (seqlen - 1);
    std::vector<float> logits(static_cast<size_t>(out_rows) * static_cast<size_t>(g.vocab_size), 0.0f);
    std::vector<float> collapsed(static_cast<size_t>(H));
    std::vector<float> normed(static_cast<size_t>(H));
    for (int r = 0; r < out_rows; ++r) {
      const int t = t0 + r;
      HcPre(h.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * H),
            pre_mix.data() + static_cast<size_t>(t) * static_cast<size_t>(HC), HC, H, collapsed.data());
      RmsNormBf16(collapsed.data(), w_.norm_weight.data(), H, g.rms_norm_eps, normed.data());
      w_.head.ApplyRow(normed.data(), logits.data() + static_cast<size_t>(r) * static_cast<size_t>(g.vocab_size),
                       /*round_out_bf16=*/false);
    }
    return logits;
  }

  // Layer-by-layer cross-slot batched forward across C >= 1 independent slots.
  // Returns [C] host logit vectors ([rows_b * vocab_size] if full_logits, else [vocab_size] per slot).
  std::vector<std::vector<float>> BatchedForward(const std::vector<Dsv41HostBatchSlot>& slots,
                                                 bool full_logits = true) const {
    const DeepseekV41Geometry& g = w_.cfg.geom;
    if (slots.empty()) throw std::invalid_argument("deepseek_v41 cpu_ref: empty batch slots");
    const size_t C = slots.size();
    if (C == 1u) {
      const auto& s = slots[0];
      if (!s.state) throw std::invalid_argument("deepseek_v41 cpu_ref: null slot state");
      return {Forward(s.input_ids, *s.state, full_logits, nullptr, s.out_dspark_taps, s.out_trace, s.moe_route)};
    }

    // Validate all slots and reject duplicate state pointers before mutating any state.
    std::vector<int> row_off(C, 0);
    std::vector<int> row_cnt(C, 0);
    std::vector<int> start_pos(C, 0);
    std::vector<Dsv41MoeRoute> eff_routes(C);
    int total_rows = 0;
    for (size_t b = 0; b < C; ++b) {
      const auto& s = slots[b];
      if (!s.state) throw std::invalid_argument("deepseek_v41 cpu_ref: null slot state");
      for (size_t prev = 0; prev < b; ++prev) {
        if (slots[prev].state == s.state) {
          throw std::invalid_argument("deepseek_v41 cpu_ref: duplicate state pointer in batch");
        }
      }
      if (s.input_ids.empty()) throw std::invalid_argument("deepseek_v41 cpu_ref: empty slot input_ids");
      if (s.moe_route.top_k < 0 || s.moe_route.top_k > g.MaxRouteK()) {
        throw std::invalid_argument("deepseek_v41 cpu_ref: moe_route top_k out of range");
      }
      const int sp = s.state->pos;
      if (sp < 0 || sp > s.state->max_seq_len || sp > max_seq_len_ ||
          s.input_ids.size() > static_cast<size_t>(s.state->max_seq_len - sp) ||
          s.input_ids.size() > static_cast<size_t>(max_seq_len_ - sp)) {
        throw std::out_of_range("deepseek_v41 cpu_ref: slot sequence exceeds max_seq_len");
      }
      const int n = static_cast<int>(s.input_ids.size());
      if (n > std::numeric_limits<int>::max() - total_rows) {
        throw std::overflow_error("deepseek_v41 cpu_ref: batch total_rows overflow");
      }
      for (int tok : s.input_ids) {
        if (tok < 0 || tok >= g.vocab_size) throw std::out_of_range("deepseek_v41 cpu_ref: token id out of vocab range");
      }
      row_off[b] = total_rows;
      row_cnt[b] = n;
      start_pos[b] = sp;
      eff_routes[b] = g.ResolveMoeRoute(s.moe_route);
      total_rows += n;
    }

    // 0. Capture rollback traces and compute per-slot Engram hashes into one packed table.
    const int n_eng_layers = static_cast<int>(w_.cfg.engram_layer_ids.size());
    const int n_eng_cols = g.EngramHashCols();
    std::vector<int64_t> all_engram_hashes;
    if (n_eng_layers > 0) {
      all_engram_hashes.reserve(static_cast<size_t>(total_rows) * static_cast<size_t>(n_eng_layers * n_eng_cols));
    }
    const int n_dspark_taps = static_cast<int>(w_.cfg.dspark_target_layer_ids.size());
    const size_t n_src = w_.cfg.kv_source_layer_ids.size();

    for (size_t b = 0; b < C; ++b) {
      const auto& s = slots[b];
      const int n = row_cnt[b];
      if (s.out_trace != nullptr) {
        s.out_trace->saved_pos = start_pos[b];
        s.out_trace->steps = n;
        s.out_trace->init_window_kv = s.state->window_kv_cache;
        s.out_trace->init_comp_kv = s.state->comp_kv_state;
        s.out_trace->init_comp_sc = s.state->comp_score_state;
        s.out_trace->step_win_write.assign(static_cast<size_t>(g.num_hidden_layers),
                                           std::vector<std::vector<float>>(static_cast<size_t>(n)));
        s.out_trace->step_comp_kv.assign(n_src, std::vector<std::vector<float>>(static_cast<size_t>(n)));
        s.out_trace->step_comp_sc.assign(n_src, std::vector<std::vector<float>>(static_cast<size_t>(n)));
        s.out_trace->saved_engram_cache = s.state->engram_hash.Cache();
      }
      if (n_eng_layers > 0) {
        const auto h_b = s.state->engram_hash.ComputeHashes(s.input_ids, start_pos[b], nullptr);
        all_engram_hashes.insert(all_engram_hashes.end(), h_b.begin(), h_b.end());
      }
      if (s.out_trace != nullptr) {
        s.out_trace->post_engram_cache = s.state->engram_hash.Cache();
      }
      if (s.out_dspark_taps != nullptr) {
        s.out_dspark_taps->assign(
            static_cast<size_t>(n) * static_cast<size_t>(std::max(1, n_dspark_taps) * g.hidden_size), 0.0f);
      }
    }

    // 1. Pack token embeddings + expand to 4 HC streams [total_rows, HC, H].
    const int H = g.hidden_size;
    const int HC = g.hc_mult;
    std::vector<float> h(static_cast<size_t>(total_rows) * static_cast<size_t>(HC * H), 0.0f);
    std::vector<Dsv41MoeRoute> row_routes(static_cast<size_t>(total_rows));
    for (size_t b = 0; b < C; ++b) {
      for (int t = 0; t < row_cnt[b]; ++t) {
        const int r = row_off[b] + t;
        row_routes[static_cast<size_t>(r)] = eff_routes[b];
        const int tok = slots[b].input_ids[static_cast<size_t>(t)];
        const float* emb = w_.embed_f32.data() + static_cast<size_t>(tok) * static_cast<size_t>(H);
        for (int c = 0; c < HC; ++c) {
          float* dst = h.data() + (static_cast<size_t>(r) * static_cast<size_t>(HC) + static_cast<size_t>(c)) *
                                      static_cast<size_t>(H);
          for (int d = 0; d < H; ++d) dst[d] = RoundBf16(emb[d]);
        }
      }
    }

    std::vector<float> pre_mix(static_cast<size_t>(total_rows) * static_cast<size_t>(HC), 0.0f);
    for (int r = 0; r < total_rows; ++r) pre_mix[static_cast<size_t>(r) * static_cast<size_t>(HC)] = 1.0f;

    std::vector<int> shared_kv_src_slot(C, -1);
    std::vector<std::vector<std::vector<int>>> shared_topk_idxs(C);
    std::vector<std::vector<std::vector<uint8_t>>> shared_candidates(C);
    for (size_t b = 0; b < C; ++b) {
      shared_topk_idxs[b].resize(static_cast<size_t>(row_cnt[b]));
      shared_candidates[b].resize(static_cast<size_t>(row_cnt[b]));
    }

    std::vector<float> attn_pre(static_cast<size_t>(total_rows) * static_cast<size_t>(HC));
    std::vector<float> attn_post(static_cast<size_t>(total_rows) * static_cast<size_t>(HC));
    std::vector<float> attn_comb(static_cast<size_t>(total_rows) * static_cast<size_t>(HC * HC));
    std::vector<float> ffn_pre(static_cast<size_t>(total_rows) * static_cast<size_t>(HC));
    std::vector<float> ffn_post(static_cast<size_t>(total_rows) * static_cast<size_t>(HC));
    std::vector<float> ffn_comb(static_cast<size_t>(total_rows) * static_cast<size_t>(HC * HC));
    std::vector<float> sub_in(static_cast<size_t>(total_rows) * static_cast<size_t>(H));
    std::vector<float> sub_out(static_cast<size_t>(total_rows) * static_cast<size_t>(H));
    std::vector<float> next_h(h.size());

    // 2. Run all backbone layers across the packed cross-slot batch.
    for (int l = 0; l < g.num_hidden_layers; ++l) {
      const HostLayer& layer = w_.layers[static_cast<size_t>(l)];

      if (layer.has_engram) {
        RunEngramLayer(layer, all_engram_hashes, total_rows, nullptr, h);
      }

      if (n_dspark_taps > 0) {
        for (int ti = 0; ti < n_dspark_taps; ++ti) {
          if (w_.cfg.dspark_target_layer_ids[static_cast<size_t>(ti)] == l) {
            const float inv_hc = 1.0f / static_cast<float>(HC);
            for (size_t b = 0; b < C; ++b) {
              if (slots[b].out_dspark_taps == nullptr) continue;
              for (int t = 0; t < row_cnt[b]; ++t) {
                const int r = row_off[b] + t;
                const float* hr = h.data() + static_cast<size_t>(r) * static_cast<size_t>(HC * H);
                float* dst_tap = slots[b].out_dspark_taps->data() +
                                 (static_cast<size_t>(t) * static_cast<size_t>(n_dspark_taps) +
                                  static_cast<size_t>(ti)) *
                                     static_cast<size_t>(H);
                for (int d = 0; d < H; ++d) {
                  float acc = 0.0f;
                  for (int c = 0; c < HC; ++c) acc += hr[static_cast<size_t>(c * H + d)];
                  dst_tap[d] = RoundBf16(acc * inv_hc);
                }
              }
            }
          }
        }
      }

      // Attention sub-block: packed HC mixes + pre-norm, per-slot KV/indexer/attention, packed HC post.
      for (int r = 0; r < total_rows; ++r) {
        const float* hr = h.data() + static_cast<size_t>(r) * static_cast<size_t>(HC * H);
        HcMixes(hr, layer.hc_attn_fn.data(), layer.hc_attn_scale.data(), layer.hc_attn_base.data(), HC, H,
                g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps,
                attn_pre.data() + static_cast<size_t>(r * HC), attn_post.data() + static_cast<size_t>(r * HC),
                attn_comb.data() + static_cast<size_t>(r * HC * HC));
        float* x_r = sub_in.data() + static_cast<size_t>(r * H);
        HcPre(hr, pre_mix.data() + static_cast<size_t>(r * HC), HC, H, x_r);
        RmsNormBf16(x_r, layer.attn_norm.data(), H, g.rms_norm_eps, x_r);
      }
      for (size_t b = 0; b < C; ++b) {
        const size_t off_el = static_cast<size_t>(row_off[b]) * static_cast<size_t>(H);
        const size_t cnt_el = static_cast<size_t>(row_cnt[b]) * static_cast<size_t>(H);
        std::vector<float> slot_in(sub_in.begin() + static_cast<ptrdiff_t>(off_el),
                                   sub_in.begin() + static_cast<ptrdiff_t>(off_el + cnt_el));
        std::vector<float> slot_out(cnt_el, 0.0f);
        RunAttentionLayer(layer, slot_in, start_pos[b], row_cnt[b], *slots[b].state, shared_kv_src_slot[b],
                          shared_topk_idxs[b], shared_candidates[b], slot_out, slots[b].out_trace);
        std::copy(slot_out.begin(), slot_out.end(), sub_out.begin() + static_cast<ptrdiff_t>(off_el));
      }
      for (int r = 0; r < total_rows; ++r) {
        HcPost(sub_out.data() + static_cast<size_t>(r * H), h.data() + static_cast<size_t>(r * HC * H),
               attn_post.data() + static_cast<size_t>(r * HC), attn_comb.data() + static_cast<size_t>(r * HC * HC), HC,
               H, next_h.data() + static_cast<size_t>(r * HC * H));
      }
      h.swap(next_h);

      // MoE FFN sub-block: packed HC mixes + pre-norm, per-row routed MoE (supports heterogeneous routes!), packed HC post.
      for (int r = 0; r < total_rows; ++r) {
        const float* hr = h.data() + static_cast<size_t>(r * HC * H);
        HcMixes(hr, layer.hc_ffn_fn.data(), layer.hc_ffn_scale.data(), layer.hc_ffn_base.data(), HC, H,
                g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps,
                ffn_pre.data() + static_cast<size_t>(r * HC), ffn_post.data() + static_cast<size_t>(r * HC),
                ffn_comb.data() + static_cast<size_t>(r * HC * HC));
        float* x_r = sub_in.data() + static_cast<size_t>(r * H);
        HcPre(hr, attn_pre.data() + static_cast<size_t>(r * HC), HC, H, x_r);
        RmsNormBf16(x_r, layer.ffn_norm.data(), H, g.rms_norm_eps, x_r);
      }
      RunMoeLayerPerRow(layer, sub_in, total_rows, nullptr, row_routes.data(), sub_out);
      for (int r = 0; r < total_rows; ++r) {
        HcPost(sub_out.data() + static_cast<size_t>(r * H), h.data() + static_cast<size_t>(r * HC * H),
               ffn_post.data() + static_cast<size_t>(r * HC), ffn_comb.data() + static_cast<size_t>(r * HC * HC), HC, H,
               next_h.data() + static_cast<size_t>(r * HC * H));
      }
      h.swap(next_h);
      pre_mix.swap(ffn_pre);
    }

    for (size_t b = 0; b < C; ++b) slots[b].state->pos = start_pos[b] + row_cnt[b];

    // 3. Final collapse -> norm -> head per slot.
    std::vector<std::vector<float>> out_logits(C);
    std::vector<float> collapsed(static_cast<size_t>(H));
    std::vector<float> normed(static_cast<size_t>(H));
    for (size_t b = 0; b < C; ++b) {
      const int n = row_cnt[b];
      const int out_rows = full_logits ? n : 1;
      const int t0 = full_logits ? 0 : (n - 1);
      out_logits[b].assign(static_cast<size_t>(out_rows) * static_cast<size_t>(g.vocab_size), 0.0f);
      for (int i = 0; i < out_rows; ++i) {
        const int r = row_off[b] + t0 + i;
        HcPre(h.data() + static_cast<size_t>(r * HC * H), pre_mix.data() + static_cast<size_t>(r * HC), HC, H,
              collapsed.data());
        RmsNormBf16(collapsed.data(), w_.norm_weight.data(), H, g.rms_norm_eps, normed.data());
        w_.head.ApplyRow(normed.data(),
                         out_logits[b].data() + static_cast<size_t>(i) * static_cast<size_t>(g.vocab_size),
                         /*round_out_bf16=*/false);
      }
    }
    return out_logits;
  }

 private:
  void RunEngramLayer(const HostLayer& layer, const std::vector<int64_t>& engram_hashes, int seqlen,
                      const std::vector<uint8_t>* engram_mask, std::vector<float>& h) const {
    const DeepseekV41Geometry& g = w_.cfg.geom;
    const int H = g.hidden_size;
    const int HC = g.hc_mult;
    const int n_eng_layers = static_cast<int>(w_.cfg.engram_layer_ids.size());
    const int n_cols = g.EngramHashCols();
    const int concat_dim = g.EngramConcatDim();
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(H));
    constexpr float kClamp = 1e-6f;

    std::vector<float> emb_concat(static_cast<size_t>(concat_dim));
    std::vector<float> kv(static_cast<size_t>(H * (HC + 1)));

    for (int t = 0; t < seqlen; ++t) {
      const size_t h_off = (static_cast<size_t>(t) * static_cast<size_t>(n_eng_layers) +
                            static_cast<size_t>(layer.engram.slot_idx)) *
                           static_cast<size_t>(n_cols);
      w_.engram_table.LookupTokenRows(layer.engram.slot_idx, engram_hashes.data() + h_off, n_cols, emb_concat.data());
      layer.engram.wkv.ApplyRow(emb_concat.data(), kv.data(), /*round_out_bf16=*/true);

      const float* key = kv.data();
      const float* val = kv.data() + static_cast<size_t>(HC * H);
      float* ht = h.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * H);
      const bool alive = (engram_mask == nullptr) || ((*engram_mask)[static_cast<size_t>(t)] != 0);

      for (int c = 0; c < HC; ++c) {
        float* hc_ptr = ht + static_cast<size_t>(c) * static_cast<size_t>(H);
        const float* kc_ptr = key + static_cast<size_t>(c) * static_cast<size_t>(H);
        const float* qw = layer.engram.q_weight.data() + static_cast<size_t>(c) * static_cast<size_t>(H);
        const float* kw = layer.engram.k_weight.data() + static_cast<size_t>(c) * static_cast<size_t>(H);
        double h_sq = 0.0;
        double k_sq = 0.0;
        double dot = 0.0;
        for (int d = 0; d < H; ++d) {
          h_sq += static_cast<double>(hc_ptr[d]) * static_cast<double>(hc_ptr[d]);
          k_sq += static_cast<double>(kc_ptr[d]) * static_cast<double>(kc_ptr[d]);
          dot += static_cast<double>(hc_ptr[d]) * static_cast<double>(qw[d] * kw[d]) * static_cast<double>(kc_ptr[d]);
        }
        const float rstd_h = 1.0f / std::sqrt(static_cast<float>(h_sq / H) + g.rms_norm_eps);
        const float rstd_k = 1.0f / std::sqrt(static_cast<float>(k_sq / H) + g.rms_norm_eps);
        const float norm_dot = static_cast<float>(dot) * (rstd_h * rstd_k) * inv_sqrt_d;
        const float signed_sq = std::copysign(std::sqrt(std::max(std::fabs(norm_dot), kClamp)), norm_dot);
        const float gate = alive ? (1.0f / (1.0f + std::exp(-signed_sq))) : 0.0f;
        for (int d = 0; d < H; ++d) {
          hc_ptr[d] = RoundBf16(hc_ptr[d] + gate * val[d]);
        }
      }
    }
  }

  void RunAttentionLayer(const HostLayer& layer, const std::vector<float>& x, int start_pos, int seqlen,
                         DeepseekV41CpuState& st, int& shared_kv_src_slot,
                         std::vector<std::vector<int>>& shared_topk_idxs,
                         std::vector<std::vector<uint8_t>>& shared_candidates, std::vector<float>& out,
                         DeepseekV41CpuState::VerifyStepTrace* out_trace = nullptr) const {
    const DeepseekV41Geometry& g = w_.cfg.geom;
    const int H = g.hidden_size;
    const int NH = g.num_attention_heads;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int QL = g.q_lora_rank;
    const int W = g.sliding_window;
    const int ratio = layer.compress_ratio;
    const int end_pos = start_pos + seqlen;
    const RopeTable& rope = (ratio > 0) ? rope_compress_ : rope_sliding_;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    // 1. Q projection + RoPE, and window KV projection + RoPE + FP8 act_quant.
    std::vector<float> qr(static_cast<size_t>(seqlen) * static_cast<size_t>(QL));
    std::vector<float> q(static_cast<size_t>(seqlen) * static_cast<size_t>(NH * HD));
    std::vector<float> cur_win_kv(static_cast<size_t>(seqlen) * static_cast<size_t>(HD));

    for (int t = 0; t < seqlen; ++t) {
      const float* xt = x.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
      float* qrt = qr.data() + static_cast<size_t>(t) * static_cast<size_t>(QL);
      layer.wq_a.ApplyRow(xt, qrt, /*round_out_bf16=*/true);
      RmsNormBf16(qrt, layer.q_norm.data(), QL, g.rms_norm_eps, qrt);

      float* qt = q.data() + static_cast<size_t>(t) * static_cast<size_t>(NH * HD);
      layer.wq_b.ApplyRow(qrt, qt, /*round_out_bf16=*/true);
      for (int h = 0; h < NH; ++h) {
        ApplyRopeAdjacentInplace(qt + static_cast<size_t>(h) * static_cast<size_t>(HD) + (HD - RD), RD, rope,
                                 start_pos + t, /*inverse=*/false);
      }

      float* kvt = cur_win_kv.data() + static_cast<size_t>(t) * static_cast<size_t>(HD);
      layer.wkv.ApplyRow(xt, kvt, /*round_out_bf16=*/true);
      RmsNormBf16(kvt, layer.kv_norm.data(), HD, g.rms_norm_eps, kvt);
      ApplyRopeAdjacentInplace(kvt + (HD - RD), RD, rope, start_pos + t, /*inverse=*/false);
      if (simulate_act_quant_) ActQuantFp8Ue8m0Inplace(kvt, HD, 32);
      if (out_trace != nullptr) {
        out_trace->step_win_write[static_cast<size_t>(layer.layer_id)][static_cast<size_t>(t)].assign(kvt, kvt + HD);
      }
    }

    // Build causal window KV bank before updating the ring buffer so chunked prefill (start_pos > 0, seqlen > 1)
    // never overwrites valid prefix KV slots before earlier tokens in the chunk attend to them.
    std::vector<float> chunk_win_bank;
    int win_bank_len = 0;
    const float* win_bank_ptr = nullptr;
    std::vector<std::vector<int>> win_idxs(static_cast<size_t>(seqlen));

    if (start_pos == 0) {
      for (int t = 0; t < seqlen; ++t) {
        const int slot = (start_pos + t) % W;
        std::memcpy(st.window_kv_cache[static_cast<size_t>(layer.layer_id)].data() +
                        static_cast<size_t>(slot) * static_cast<size_t>(HD),
                    cur_win_kv.data() + static_cast<size_t>(t) * static_cast<size_t>(HD),
                    static_cast<size_t>(HD) * sizeof(float));
      }
      win_bank_len = seqlen;
      win_bank_ptr = cur_win_kv.data();
      const int win_k = std::min(seqlen, W);
      for (int t = 0; t < seqlen; ++t) {
        win_idxs[static_cast<size_t>(t)].resize(static_cast<size_t>(win_k), -1);
        const int base = std::max(0, t - W + 1);
        for (int j = 0; j < win_k; ++j) {
          const int p = base + j;
          win_idxs[static_cast<size_t>(t)][static_cast<size_t>(j)] = (p <= t) ? p : -1;
        }
      }
    } else if (seqlen == 1) {
      const int slot = start_pos % W;
      std::memcpy(st.window_kv_cache[static_cast<size_t>(layer.layer_id)].data() +
                      static_cast<size_t>(slot) * static_cast<size_t>(HD),
                  cur_win_kv.data(), static_cast<size_t>(HD) * sizeof(float));
      win_bank_len = W;
      win_bank_ptr = st.window_kv_cache[static_cast<size_t>(layer.layer_id)].data();
      win_idxs[0].resize(static_cast<size_t>(W), -1);
      const int oldest = (start_pos % W) + 1;
      int out_i = 0;
      for (int p = oldest; p < W; ++p) win_idxs[0][static_cast<size_t>(out_i++)] = (p <= start_pos) ? p : -1;
      for (int p = 0; p < oldest; ++p) win_idxs[0][static_cast<size_t>(out_i++)] = (p <= start_pos) ? p : -1;
    } else {
      // Multi-token continuation chunk (start_pos > 0, seqlen > 1): snapshot prior window in chronological order,
      // append cur_win_kv into a temporary bank, then update the persistent ring buffer.
      const int prev_len = std::min(start_pos, W);
      const int prev_first = start_pos - prev_len;
      win_bank_len = prev_len + seqlen;
      chunk_win_bank.resize(static_cast<size_t>(win_bank_len) * static_cast<size_t>(HD));
      const float* ring = st.window_kv_cache[static_cast<size_t>(layer.layer_id)].data();
      for (int i = 0; i < prev_len; ++i) {
        const int slot = (prev_first + i) % W;
        std::memcpy(chunk_win_bank.data() + static_cast<size_t>(i) * static_cast<size_t>(HD),
                    ring + static_cast<size_t>(slot) * static_cast<size_t>(HD),
                    static_cast<size_t>(HD) * sizeof(float));
      }
      std::memcpy(chunk_win_bank.data() + static_cast<size_t>(prev_len) * static_cast<size_t>(HD), cur_win_kv.data(),
                  static_cast<size_t>(seqlen) * static_cast<size_t>(HD) * sizeof(float));
      win_bank_ptr = chunk_win_bank.data();

      for (int t = 0; t < seqlen; ++t) {
        const int slot = (start_pos + t) % W;
        std::memcpy(st.window_kv_cache[static_cast<size_t>(layer.layer_id)].data() +
                        static_cast<size_t>(slot) * static_cast<size_t>(HD),
                    cur_win_kv.data() + static_cast<size_t>(t) * static_cast<size_t>(HD),
                    static_cast<size_t>(HD) * sizeof(float));
      }

      const int win_k = std::min(end_pos, W);
      for (int t = 0; t < seqlen; ++t) {
        win_idxs[static_cast<size_t>(t)].resize(static_cast<size_t>(win_k), -1);
        const int cur_bank_pos = prev_len + t;
        const int base = std::max(0, cur_bank_pos - W + 1);
        for (int j = 0; j < win_k; ++j) {
          const int bp = base + j;
          win_idxs[static_cast<size_t>(t)][static_cast<size_t>(j)] = (bp <= cur_bank_pos) ? bp : -1;
        }
      }
    }

    // 2. Compressed KV + Two-Level Sparse Indexer (when ratio > 0).
    int compress_len = 0;
    if (ratio > 0) {
      compress_len = end_pos / ratio;
      std::vector<float> new_latents;
      int first_new_group = start_pos / ratio;
      int n_new_groups = 0;

      if (layer.is_kv_source) {
        shared_kv_src_slot = w_.cfg.KvSourceSlotIndex(layer.layer_id);
        if (ratio == 1) {
          n_new_groups = seqlen;
          first_new_group = start_pos;
          new_latents.resize(static_cast<size_t>(seqlen) * static_cast<size_t>(HD));
          for (int t = 0; t < seqlen; ++t) {
            float* dst = new_latents.data() + static_cast<size_t>(t) * static_cast<size_t>(HD);
            layer.compressor.wkv.ApplyRow(x.data() + static_cast<size_t>(t) * static_cast<size_t>(H), dst,
                                          /*round_out_bf16=*/true);
            RmsNormBf16(dst, layer.compressor.norm_weight.data(), HD, g.rms_norm_eps, dst);
          }
        } else {
          // Ratio > 1: FP32 softmax pooling over groups of `ratio` tokens with persistent state.
          std::vector<float> kv_tmp(static_cast<size_t>(HD));
          std::vector<float> sc_tmp(static_cast<size_t>(HD));
          std::vector<float>& kv_st = st.comp_kv_state[static_cast<size_t>(shared_kv_src_slot)];
          std::vector<float>& sc_st = st.comp_score_state[static_cast<size_t>(shared_kv_src_slot)];
          for (int t = 0; t < seqlen; ++t) {
            const int pos = start_pos + t;
            const int slot = pos % ratio;
            const float* xt = x.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
            layer.compressor.wkv.ApplyRow(xt, kv_tmp.data(), /*round_out_bf16=*/false);
            layer.compressor.wgate.ApplyRow(xt, sc_tmp.data(), /*round_out_bf16=*/false);
            std::memcpy(kv_st.data() + static_cast<size_t>(slot) * static_cast<size_t>(HD), kv_tmp.data(),
                        static_cast<size_t>(HD) * sizeof(float));
            std::memcpy(sc_st.data() + static_cast<size_t>(slot) * static_cast<size_t>(HD), sc_tmp.data(),
                        static_cast<size_t>(HD) * sizeof(float));
            if (out_trace != nullptr) {
              out_trace->step_comp_kv[static_cast<size_t>(shared_kv_src_slot)][static_cast<size_t>(t)] = kv_st;
              out_trace->step_comp_sc[static_cast<size_t>(shared_kv_src_slot)][static_cast<size_t>(t)] = sc_st;
            }
            if (((pos + 1) % ratio) == 0) {
              if (n_new_groups == 0) first_new_group = pos / ratio;
              const size_t base = new_latents.size();
              new_latents.resize(base + static_cast<size_t>(HD));
              for (int d = 0; d < HD; ++d) {
                float smax = sc_st[static_cast<size_t>(d)];
                for (int r = 1; r < ratio; ++r) smax = std::max(smax, sc_st[static_cast<size_t>(r * HD + d)]);
                float ssum = 0.0f;
                float pooled = 0.0f;
                for (int r = 0; r < ratio; ++r) {
                  const float ew = std::exp(sc_st[static_cast<size_t>(r * HD + d)] - smax);
                  ssum += ew;
                  pooled += ew * kv_st[static_cast<size_t>(r * HD + d)];
                }
                new_latents[base + static_cast<size_t>(d)] = RoundBf16(pooled / ssum);
              }
              RmsNormBf16(new_latents.data() + base, layer.compressor.norm_weight.data(), HD, g.rms_norm_eps,
                          new_latents.data() + base);
              ++n_new_groups;
            }
          }
        }
      }

      // Indexer runs BEFORE compressed KV RoPE + FP4 quant (needs pre-RoPE latent!).
      if (layer.is_index_source) {
        if (compress_len == 0) {
          for (int t = 0; t < seqlen; ++t) shared_topk_idxs[static_cast<size_t>(t)].clear();
        } else {
          RunIndexer(layer, x, qr, new_latents, first_new_group, n_new_groups, start_pos, seqlen, win_bank_len,
                     shared_kv_src_slot, st, shared_topk_idxs, shared_candidates);
        }
      }

      // Now rotate newly completed latents, quantize FP4 g16 E4M3, and store in compress_kv_cache.
      if (layer.is_kv_source && n_new_groups > 0) {
        float* ccache = st.compress_kv_cache[static_cast<size_t>(shared_kv_src_slot)].data();
        for (int g_i = 0; g_i < n_new_groups; ++g_i) {
          const int grp_idx = first_new_group + g_i;
          float* lat = new_latents.data() + static_cast<size_t>(g_i) * static_cast<size_t>(HD);
          ApplyRopeAdjacentInplace(lat + (HD - RD), RD, rope, grp_idx * ratio, /*inverse=*/false);
          if (simulate_act_quant_) Fp4ActQuantInplace(lat, HD, 16, /*scale_e4m3=*/true);
          std::memcpy(ccache + static_cast<size_t>(grp_idx) * static_cast<size_t>(HD), lat,
                      static_cast<size_t>(HD) * sizeof(float));
        }
      }
    }

    // 3. Concatenate KV bank [window_kv, compress_kv] and run sparse_attn + inverse RoPE + wo_a/wo_b.
    std::vector<float> kv_bank(static_cast<size_t>(win_bank_len + compress_len) * static_cast<size_t>(HD));
    std::memcpy(kv_bank.data(), win_bank_ptr, static_cast<size_t>(win_bank_len) * static_cast<size_t>(HD) * sizeof(float));
    if (ratio > 0 && compress_len > 0) {
      std::memcpy(kv_bank.data() + static_cast<size_t>(win_bank_len) * static_cast<size_t>(HD),
                  st.compress_kv_cache[static_cast<size_t>(shared_kv_src_slot)].data(),
                  static_cast<size_t>(compress_len) * static_cast<size_t>(HD) * sizeof(float));
    }

    std::vector<float> attn_o(static_cast<size_t>(NH * HD));
    std::vector<float> o_mid(static_cast<size_t>(g.OTotalRank()));
    const int grp_in = g.OGroupInDim();

    for (int t = 0; t < seqlen; ++t) {
      std::vector<int> idxs = win_idxs[static_cast<size_t>(t)];
      if (ratio > 0) {
        const auto& cidxs = shared_topk_idxs[static_cast<size_t>(t)];
        idxs.insert(idxs.end(), cidxs.begin(), cidxs.end());
      }
      SparseAttnToken(q.data() + static_cast<size_t>(t) * static_cast<size_t>(NH * HD), kv_bank.data(),
                      layer.attn_sink.data(), idxs.data(), static_cast<int>(idxs.size()), NH, HD, attn_scale,
                      attn_o.data());
      for (int h = 0; h < NH; ++h) {
        ApplyRopeAdjacentInplace(attn_o.data() + static_cast<size_t>(h) * static_cast<size_t>(HD) + (HD - RD), RD, rope,
                                 start_pos + t, /*inverse=*/true);
      }
      if (simulate_act_quant_) {
        for (int grp = 0; grp < g.o_groups; ++grp) {
          ActQuantFp8Ue8m0Inplace(attn_o.data() + static_cast<size_t>(grp) * static_cast<size_t>(grp_in), grp_in, 32);
        }
      }
      for (int grp = 0; grp < g.o_groups; ++grp) {
        layer.wo_a_groups[static_cast<size_t>(grp)].ApplyRow(
            attn_o.data() + static_cast<size_t>(grp) * static_cast<size_t>(grp_in),
            o_mid.data() + static_cast<size_t>(grp) * static_cast<size_t>(g.o_lora_rank), /*round_out_bf16=*/true);
      }
      layer.wo_b.ApplyRow(o_mid.data(), out.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
                          /*round_out_bf16=*/true);
    }
  }

  void RunIndexer(const HostLayer& layer, const std::vector<float>& x, const std::vector<float>& qr,
                  const std::vector<float>& new_latents, int first_new_group, int n_new_groups, int start_pos,
                  int seqlen, int offset, int kv_src_slot, DeepseekV41CpuState& st,
                  std::vector<std::vector<int>>& shared_topk_idxs,
                  std::vector<std::vector<uint8_t>>& shared_candidates) const {
    const DeepseekV41Geometry& g = w_.cfg.geom;
    const int ratio = layer.compress_ratio;
    const int IHD = g.index_head_dim;
    const int INH = g.index_n_heads;
    const int RD = g.qk_rope_head_dim;
    const int end_pos = start_pos + seqlen;
    const int end_comp = end_pos / ratio;
    const bool is_cand_src = (layer.layer_id == g.candidate_source_layer_id);
    const bool uses_cand = (g.candidate_source_layer_id >= 0 && g.candidate_source_layer_id < layer.layer_id);

    // 1. Append index keys if this layer owns k_cache.
    if (layer.indexer.owns_k && n_new_groups > 0) {
      float* kcache = st.index_k_cache[static_cast<size_t>(kv_src_slot)].data();
      std::vector<float> kbuf(static_cast<size_t>(IHD));
      for (int g_i = 0; g_i < n_new_groups; ++g_i) {
        const int grp_idx = first_new_group + g_i;
        layer.indexer.wk.ApplyRow(new_latents.data() + static_cast<size_t>(g_i) * static_cast<size_t>(g.head_dim),
                                  kbuf.data(), /*round_out_bf16=*/true);
        RmsNormBf16(kbuf.data(), layer.indexer.k_norm.data(), IHD, g.rms_norm_eps, kbuf.data());
        ApplyRopeAdjacentInplace(kbuf.data() + (IHD - RD), RD, rope_compress_, grp_idx * ratio, /*inverse=*/false);
        if (simulate_act_quant_) Fp4ActQuantInplace(kbuf.data(), IHD, 32, /*scale_e4m3=*/false);
        std::memcpy(kcache + static_cast<size_t>(grp_idx) * static_cast<size_t>(IHD), kbuf.data(),
                    static_cast<size_t>(IHD) * sizeof(float));
      }
    }

    // 2. Score queries against index_k_cache[kv_src_slot][0..end_comp-1].
    const float* kcache = st.index_k_cache[static_cast<size_t>(kv_src_slot)].data();
    const float w_scale = (1.0f / std::sqrt(static_cast<float>(IHD))) * (1.0f / std::sqrt(static_cast<float>(INH)));
    std::vector<float> q_idx(static_cast<size_t>(INH * IHD));
    std::vector<float> head_w(static_cast<size_t>(INH));
    const int topk = std::min(g.index_topk, end_comp);

    for (int t = 0; t < seqlen; ++t) {
      const int pos = start_pos + t;
      const int comp_len = (pos + 1) / ratio;
      layer.indexer.wq_b.ApplyRow(qr.data() + static_cast<size_t>(t) * static_cast<size_t>(g.q_lora_rank), q_idx.data(),
                                  /*round_out_bf16=*/true);
      for (int h = 0; h < INH; ++h) {
        float* qh = q_idx.data() + static_cast<size_t>(h) * static_cast<size_t>(IHD);
        ApplyRopeAdjacentInplace(qh + (IHD - RD), RD, rope_compress_, pos, /*inverse=*/false);
        if (simulate_act_quant_) Fp4ActQuantInplace(qh, IHD, 32, /*scale_e4m3=*/false);
      }
      layer.indexer.weights_proj.ApplyRow(x.data() + static_cast<size_t>(t) * static_cast<size_t>(g.hidden_size),
                                          head_w.data(), /*round_out_bf16=*/true);
      for (int h = 0; h < INH; ++h) head_w[static_cast<size_t>(h)] *= w_scale;

      std::vector<float> scores(static_cast<size_t>(end_comp), -std::numeric_limits<float>::infinity());
      for (int c = 0; c < std::min(comp_len, end_comp); ++c) {
        const float* kc = kcache + static_cast<size_t>(c) * static_cast<size_t>(IHD);
        float s_total = 0.0f;
        for (int h = 0; h < INH; ++h) {
          const float* qh = q_idx.data() + static_cast<size_t>(h) * static_cast<size_t>(IHD);
          float dot = 0.0f;
          for (int d = 0; d < IHD; ++d) dot += qh[d] * kc[d];
          if (dot > 0.0f) s_total += dot * head_w[static_cast<size_t>(h)];
        }
        scores[static_cast<size_t>(c)] = s_total;
      }

      if (is_cand_src) {
        shared_candidates[static_cast<size_t>(t)] =
            SelectCandidateBlocks(scores, comp_len, g.candidate_topk_blocks, g.candidate_block_size);
      } else if (uses_cand) {
        const auto& mask = shared_candidates[static_cast<size_t>(t)];
        for (int c = 0; c < end_comp; ++c) {
          if (static_cast<size_t>(c) >= mask.size() || !mask[static_cast<size_t>(c)]) {
            scores[static_cast<size_t>(c)] = -std::numeric_limits<float>::infinity();
          }
        }
      }

      std::vector<int> order(static_cast<size_t>(end_comp));
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + topk, order.end(), [&](int a, int b) {
        const float sa = scores[static_cast<size_t>(a)];
        const float sb = scores[static_cast<size_t>(b)];
        if (sa != sb) return sa > sb;
        return a < b;
      });
      std::vector<int> sel(order.begin(), order.begin() + topk);
      std::sort(sel.begin(), sel.end());
      for (int& idx : sel) {
        const bool valid = (idx >= 0 && idx < comp_len && scores[static_cast<size_t>(idx)] > -std::numeric_limits<float>::infinity());
        idx = valid ? (idx + offset) : -1;
      }
      shared_topk_idxs[static_cast<size_t>(t)] = std::move(sel);
    }
  }

  void RunMoeLayer(const HostLayer& layer, const std::vector<float>& x, int seqlen,
                   const std::vector<uint8_t>* image_mask, Dsv41MoeRoute route, std::vector<float>& out) const {
    std::vector<Dsv41MoeRoute> routes(static_cast<size_t>(seqlen), route);
    RunMoeLayerPerRow(layer, x, seqlen, image_mask, routes.data(), out);
  }

  void RunMoeLayerPerRow(const HostLayer& layer, const std::vector<float>& x, int seqlen,
                         const std::vector<uint8_t>* image_mask, const Dsv41MoeRoute* row_routes,
                         std::vector<float>& out) const {
    const DeepseekV41Geometry& g = w_.cfg.geom;
    const int H = g.hidden_size;
    const int I = g.moe_intermediate_size;
    const int E = g.n_routed_experts;
    const int native_k = g.num_experts_per_tok;

    const int buf_I = std::max(I, I * std::max(1, g.n_shared_experts));
    std::vector<float> logits(static_cast<size_t>(E));
    std::vector<float> scores(static_cast<size_t>(E));
    std::vector<float> gate_buf(static_cast<size_t>(buf_I));
    std::vector<float> up_buf(static_cast<size_t>(buf_I));
    std::vector<float> act_buf(static_cast<size_t>(buf_I));
    std::vector<float> exp_out(static_cast<size_t>(H));
    std::vector<float> acc(static_cast<size_t>(H));

    auto run_expert = [&](const HostExpert& ex, const float* xt, float route_w, bool has_w, float* dst) {
      const int ex_I = ex.w1.out_dim;
      if (ex_I <= 0 || ex_I > buf_I || ex.w3.out_dim != ex_I || ex.w2.in_dim != ex_I) {
        throw std::invalid_argument("deepseek_v41 cpu_ref: expert intermediate dimension mismatch");
      }
      ex.w1.ApplyRow(xt, gate_buf.data(), /*round_out_bf16=*/true);
      ex.w3.ApplyRow(xt, up_buf.data(), /*round_out_bf16=*/true);
      for (int i = 0; i < ex_I; ++i) {
        float gv = gate_buf[static_cast<size_t>(i)];
        float uv = up_buf[static_cast<size_t>(i)];
        if (g.swiglu_limit > 0.0f) {
          uv = std::clamp(uv, -g.swiglu_limit, g.swiglu_limit);
          gv = std::min(gv, g.swiglu_limit);
        }
        const float silu = gv / (1.0f + std::exp(-gv));
        float mid = silu * uv;
        if (has_w) mid *= route_w;
        act_buf[static_cast<size_t>(i)] = RoundBf16(mid);
      }
      ex.w2.ApplyRow(act_buf.data(), dst, /*round_out_bf16=*/true);
    };

    for (int t = 0; t < seqlen; ++t) {
      const Dsv41MoeRoute route = row_routes[t];
      const int K = route.top_k > 0 ? route.top_k : native_k;
      const int denom_k = route.alpha_norm ? native_k : K;
      const int select_k = std::max(K, denom_k);
      const bool do_norm = g.norm_topk_prob && (native_k > 1 || denom_k > 1);

      const float* xt = x.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
      layer.gate_proj.ApplyRow(xt, logits.data(), /*round_out_bf16=*/false);
      if (g.gate_temp != 1.0f) {
        const float inv_temp = 1.0f / g.gate_temp;
        for (int e = 0; e < E; ++e) logits[static_cast<size_t>(e)] *= inv_temp;
      }

      if (w_.cfg.scoring_func == "softmax") {
        float m = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < E; ++e) {
          if (!std::isnan(logits[static_cast<size_t>(e)])) m = std::max(m, logits[static_cast<size_t>(e)]);
        }
        float s = 0.0f;
        for (int e = 0; e < E; ++e) {
          const float v = logits[static_cast<size_t>(e)];
          scores[static_cast<size_t>(e)] = std::isnan(v) ? 0.0f : std::exp(v - m);
          s += scores[static_cast<size_t>(e)];
        }
        for (int e = 0; e < E; ++e) scores[static_cast<size_t>(e)] /= (s + 1e-20f);
      } else if (w_.cfg.scoring_func == "sigmoid") {
        for (int e = 0; e < E; ++e) scores[static_cast<size_t>(e)] = 1.0f / (1.0f + std::exp(-logits[static_cast<size_t>(e)]));
      } else {
        // sqrtsoftplus: sqrt(log1p(exp(z))) with numerically stable branch for large z.
        for (int e = 0; e < E; ++e) {
          const float z = logits[static_cast<size_t>(e)];
          const float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
          scores[static_cast<size_t>(e)] = std::sqrt(sp);
        }
      }

      const bool is_img = (image_mask != nullptr && (*image_mask)[static_cast<size_t>(t)] != 0 && !layer.gate_bias_vl.empty());
      const float* bias = is_img ? layer.gate_bias_vl.data() : layer.gate_bias.data();

      std::vector<int> order(static_cast<size_t>(E));
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + select_k, order.end(), [&](int a, int b) {
        const float sa = scores[static_cast<size_t>(a)] + bias[a];
        const float sb = scores[static_cast<size_t>(b)] + bias[b];
        const bool na = std::isnan(sa);
        const bool nb = std::isnan(sb);
        if (na != nb) return !na;
        if (na) return a < b;
        if (sa != sb) return sa > sb;
        return a < b;
      });

      std::vector<float> weights(static_cast<size_t>(K));
      for (int k = 0; k < K; ++k) {
        weights[static_cast<size_t>(k)] = scores[static_cast<size_t>(order[static_cast<size_t>(k)])];
      }
      float wsum = 0.0f;
      for (int k = 0; k < denom_k; ++k) {
        wsum += scores[static_cast<size_t>(order[static_cast<size_t>(k)])];
      }
      if (do_norm) {
        for (int k = 0; k < K; ++k) weights[static_cast<size_t>(k)] /= (wsum + 1e-20f);
      }
      for (int k = 0; k < K; ++k) weights[static_cast<size_t>(k)] *= g.routed_scaling_factor;

      std::fill(acc.begin(), acc.end(), 0.0f);
      for (int k = 0; k < K; ++k) {
        const int e = order[static_cast<size_t>(k)];
        run_expert(layer.experts[static_cast<size_t>(e)], xt, weights[static_cast<size_t>(k)], true, exp_out.data());
        for (int d = 0; d < H; ++d) acc[static_cast<size_t>(d)] += exp_out[static_cast<size_t>(d)];
      }
      if (g.n_shared_experts > 0) {
        run_expert(layer.shared_expert, xt, 1.0f, false, exp_out.data());
        for (int d = 0; d < H; ++d) acc[static_cast<size_t>(d)] += exp_out[static_cast<size_t>(d)];
      }
      float* dst = out.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
      for (int d = 0; d < H; ++d) dst[d] = RoundBf16(acc[static_cast<size_t>(d)]);
    }
  }

  DeepseekV41HostWeights w_;
  int max_seq_len_ = 0;
  bool simulate_act_quant_ = true;
  RopeTable rope_sliding_;
  RopeTable rope_compress_;
};

// Convenience reference helpers for cross-slot batched AR decode and batched speculative verify.
inline std::vector<std::vector<float>> RunDsv41BatchedDecodeRef(
    const DeepseekV41CpuModel& model, const std::vector<DeepseekV41CpuState*>& states, const std::vector<int>& tokens,
    const std::vector<Dsv41MoeRoute>& routes = {}, std::vector<std::vector<float>>* out_taps = nullptr) {
  if (states.size() != tokens.size() || (!routes.empty() && routes.size() != states.size())) {
    throw std::invalid_argument("deepseek_v41 cpu_ref: RunDsv41BatchedDecodeRef size mismatch");
  }
  if (out_taps != nullptr) out_taps->assign(states.size(), {});
  std::vector<Dsv41HostBatchSlot> slots(states.size());
  for (size_t b = 0; b < states.size(); ++b) {
    slots[b].state = states[b];
    slots[b].input_ids = {tokens[b]};
    slots[b].moe_route = routes.empty() ? Dsv41MoeRoute{} : routes[b];
    slots[b].out_dspark_taps = out_taps ? &(*out_taps)[b] : nullptr;
  }
  return model.BatchedForward(slots, /*full_logits=*/false);
}

inline std::vector<std::vector<float>> RunDsv41BatchedVerifyRef(const DeepseekV41CpuModel& model,
                                                                const std::vector<Dsv41HostBatchSlot>& slots) {
  return model.BatchedForward(slots, /*full_logits=*/true);
}

}  // namespace crucible::deepseekv41
