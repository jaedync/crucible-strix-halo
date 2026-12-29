// Pure-host DSpark 3-layer speculative drafter (mtp.0..2, dspark_block_size = 5, markov_head, confidence_head)
// and lossless trunk rollback state for deepseek_v41 (DeepseekV41ForCausalLM). Zero HIP dependency.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cpu_ref.h"
#include "draft_overlay.h"
#include "pack_reader.h"

namespace crucible::deepseekv41 {

struct HostDsparkLayer {
  int mtp_idx = 0;
  std::vector<float> attn_norm;
  std::vector<float> ffn_norm;
  std::vector<float> hc_attn_fn;
  std::vector<float> hc_attn_base;
  std::vector<float> hc_attn_scale;
  std::vector<float> hc_ffn_fn;
  std::vector<float> hc_ffn_base;
  std::vector<float> hc_ffn_scale;

  std::vector<float> attn_sink;
  HostLinear wq_a;
  std::vector<float> q_norm;
  HostLinear wq_b;
  HostLinear wkv;
  std::vector<float> kv_norm;
  std::vector<HostLinear> wo_a_groups;
  HostLinear wo_b;

  HostLinear gate_proj;
  std::vector<float> gate_bias;
  std::vector<HostExpert> experts;
  HostExpert shared_expert;
};

struct HostDsparkWeights {
  bool loaded = false;
  int n_routed_experts = 0;
  int topk = 0;
  HostLinear main_proj;
  std::vector<float> main_norm;
  std::vector<HostDsparkLayer> layers;
  std::vector<float> final_norm;
  std::vector<float> markov_w1;  // [vocab_size, dspark_markov_rank]
  HostLinear markov_w2;          // [dspark_markov_rank -> vocab_size]
  HostLinear confidence_proj;    // [hidden_size + dspark_markov_rank -> 1]
  bool has_confidence = false;
  std::string draft_overlay_sha256;
};

template <class Reader>
inline HostDsparkWeights TryLoadHostDsparkWeightsFromReader(Reader& ck, const DeepseekV41Config& cfg) {
  HostDsparkWeights out;
  const DeepseekV41Geometry& g = cfg.geom;
  if (g.num_nextn_predict_layers <= 0) return out;
  if (!ck.Has("mtp.0.main_proj.trellis") && !ck.Has("mtp.0.main_proj.weight")) return out;

  const int n_taps = std::max<int>(1, static_cast<int>(cfg.dspark_target_layer_ids.size()));
  const int dspark_e = g.dspark_n_routed_experts > 0 ? g.dspark_n_routed_experts : g.n_routed_experts;
  const int dspark_k = g.dspark_num_experts_per_tok > 0 ? g.dspark_num_experts_per_tok : g.num_experts_per_tok;
  out.loaded = true;
  out.n_routed_experts = dspark_e;
  out.topk = dspark_k;
  out.main_proj = pack_detail::LoadLinear(ck, "mtp.0.main_proj", n_taps * g.hidden_size, g.hidden_size);
  out.main_norm = pack_detail::LoadTensorF32(ck, "mtp.0.main_norm.weight", {g.hidden_size});

  const int grp_in = g.OGroupInDim();
  out.layers.resize(static_cast<size_t>(g.num_nextn_predict_layers));
  for (int m = 0; m < g.num_nextn_predict_layers; ++m) {
    HostDsparkLayer& ml = out.layers[static_cast<size_t>(m)];
    ml.mtp_idx = m;
    const std::string mp = "mtp." + std::to_string(m);
    const std::string ap = mp + ".attn";
    const std::string fp = mp + ".ffn";

    ml.attn_norm = pack_detail::LoadTensorF32(ck, mp + ".attn_norm.weight", {g.hidden_size});
    ml.ffn_norm = pack_detail::LoadTensorF32(ck, mp + ".ffn_norm.weight", {g.hidden_size});
    ml.hc_attn_fn = pack_detail::LoadTensorF32(ck, mp + ".hc_attn_fn", {g.MixHcDim(), g.HcFlatDim()});
    ml.hc_attn_base = pack_detail::LoadTensorF32(ck, mp + ".hc_attn_base", {g.MixHcDim()});
    ml.hc_attn_scale = pack_detail::LoadTensorF32(ck, mp + ".hc_attn_scale", {3});
    ml.hc_ffn_fn = pack_detail::LoadTensorF32(ck, mp + ".hc_ffn_fn", {g.MixHcDim(), g.HcFlatDim()});
    ml.hc_ffn_base = pack_detail::LoadTensorF32(ck, mp + ".hc_ffn_base", {g.MixHcDim()});
    ml.hc_ffn_scale = pack_detail::LoadTensorF32(ck, mp + ".hc_ffn_scale", {3});

    ml.attn_sink = pack_detail::LoadTensorF32(ck, ap + ".attn_sink", {g.num_attention_heads});
    ml.wq_a = pack_detail::LoadLinear(ck, ap + ".wq_a", g.hidden_size, g.q_lora_rank);
    ml.q_norm = pack_detail::LoadTensorF32(ck, ap + ".q_norm.weight", {g.q_lora_rank});
    ml.wq_b = pack_detail::LoadLinear(ck, ap + ".wq_b", g.q_lora_rank, g.num_attention_heads * g.head_dim);
    ml.wkv = pack_detail::LoadLinear(ck, ap + ".wkv", g.hidden_size, g.head_dim);
    ml.kv_norm = pack_detail::LoadTensorF32(ck, ap + ".kv_norm.weight", {g.head_dim});

    ml.wo_a_groups.resize(static_cast<size_t>(g.o_groups));
    if (ck.Has(ap + ".wo_a.slice.0.trellis") || ck.Has(ap + ".wo_a.slice.0.weight")) {
      for (int grp = 0; grp < g.o_groups; ++grp) {
        ml.wo_a_groups[static_cast<size_t>(grp)] =
            pack_detail::LoadLinear(ck, ap + ".wo_a.slice." + std::to_string(grp), grp_in, g.o_lora_rank);
      }
    } else {
      const std::vector<float> full = pack_detail::LoadDenseLinear(ck, ap + ".wo_a", grp_in, g.OTotalRank());
      const size_t slice_elems = static_cast<size_t>(g.o_lora_rank) * static_cast<size_t>(grp_in);
      for (int grp = 0; grp < g.o_groups; ++grp) {
        HostLinear& sl = ml.wo_a_groups[static_cast<size_t>(grp)];
        sl.in_dim = grp_in;
        sl.out_dim = g.o_lora_rank;
        sl.exl3_k = 0;
        sl.weight_f32.assign(full.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(grp) * slice_elems),
                             full.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(grp + 1) * slice_elems));
      }
    }
    ml.wo_b = pack_detail::LoadLinear(ck, ap + ".wo_b", g.OTotalRank(), g.hidden_size);

    ml.gate_proj = pack_detail::LoadLinear(ck, fp + ".gate", g.hidden_size, dspark_e);
    ml.gate_bias = pack_detail::LoadTensorF32(
        ck, pack_detail::PickName(ck, fp + ".gate.bias", fp + ".gate.e_score_correction_bias"), {dspark_e});
    ml.experts.resize(static_cast<size_t>(dspark_e));
    for (int e = 0; e < dspark_e; ++e) {
      ml.experts[static_cast<size_t>(e)] =
          pack_detail::LoadExpert(ck, fp + ".experts." + std::to_string(e), g.hidden_size, g.moe_intermediate_size);
    }
    if (g.n_shared_experts > 0) {
      ml.shared_expert = pack_detail::LoadExpert(ck, fp + ".shared_experts", g.hidden_size,
                                                 g.moe_intermediate_size * g.n_shared_experts);
    }
  }

  const std::string last = "mtp." + std::to_string(g.num_nextn_predict_layers - 1);
  out.final_norm = pack_detail::LoadTensorF32(ck, last + ".norm.weight", {g.hidden_size});
  if (g.dspark_markov_rank > 0) {
    out.markov_w1 = pack_detail::LoadTensorF32(
        ck, pack_detail::PickName(ck, last + ".markov_head.markov_w1.weight", last + ".markov_head.embed.weight"),
        {g.vocab_size, g.dspark_markov_rank});
    out.markov_w2 = pack_detail::LoadLinearAlt(ck, last + ".markov_head.markov_w2", last + ".markov_head.head",
                                               g.dspark_markov_rank, g.vocab_size);
  }
  if (ck.Has(last + ".confidence_head.proj.weight") || ck.Has(last + ".confidence_head.proj.trellis")) {
    out.confidence_proj =
        pack_detail::LoadLinear(ck, last + ".confidence_head.proj", g.hidden_size + g.dspark_markov_rank, 1);
    out.has_confidence = true;
  }
  return out;
}

inline HostDsparkWeights TryLoadHostDsparkWeights(st::Checkpoint& index, const DeepseekV41Config& cfg) {
  Dsv41TensorReader ck(index);
  return TryLoadHostDsparkWeightsFromReader(ck, cfg);
}

inline HostDsparkWeights LoadHostDsparkWeightsFromOverlay(Dsv41DraftOverlay& overlay, const DeepseekV41Config& cfg) {
  if (!overlay.Loaded()) return {};
  HostDsparkWeights out = TryLoadHostDsparkWeightsFromReader(overlay, cfg);
  overlay.VerifyUnmodified();
  out.draft_overlay_sha256 = overlay.Sha256Hex();
  return out;
}

inline HostDsparkWeights LoadHostDsparkWeightsFromDir(const std::string& dir, const DeepseekV41Config& cfg,
                                                      const std::string& draft_overlay = {},
                                                      const std::string& draft_overlay_sha256 = {},
                                                      bool exact = false) {
  if (!draft_overlay.empty() || !draft_overlay_sha256.empty()) {
    Dsv41DraftOverlay overlay(cfg, exact, /*mtp_enabled=*/true, draft_overlay, draft_overlay_sha256);
    return LoadHostDsparkWeightsFromOverlay(overlay, cfg);
  }
  st::Checkpoint ck(dir);
  return TryLoadHostDsparkWeights(ck, cfg);
}

struct DeepseekV41DsparkCpuState {
  int pos = 0;
  std::vector<std::vector<float>> mtp_window_kv_cache;  // [n_mtp][sliding_window * head_dim]

  void Init(const DeepseekV41Config& cfg) {
    pos = 0;
    const DeepseekV41Geometry& g = cfg.geom;
    mtp_window_kv_cache.assign(
        static_cast<size_t>(std::max(0, g.num_nextn_predict_layers)),
        std::vector<float>(static_cast<size_t>(g.sliding_window) * static_cast<size_t>(g.head_dim), 0.0f));
  }

  void Reset() {
    pos = 0;
    for (auto& v : mtp_window_kv_cache) std::fill(v.begin(), v.end(), 0.0f);
  }
};

struct DsparkProposal {
  std::vector<int> draft_tokens;    // up to dspark_block_size tokens
  std::vector<float> confidences;   // sigmoid(confidence_head) per block slot
  int confidence_keep_len = 0;      // longest prefix >= threshold
};

struct Dsv41HostDsparkUpdateSlot {
  DeepseekV41DsparkCpuState* state = nullptr;
  const std::vector<float>* target_taps = nullptr;
  int n_rows = 0;
};

// Pure-host DSpark 3-layer speculative drafter matching DeepSeek-V4.1-Flash reference (DSparkAttention +
// DSparkInputLayer + markov_head + confidence_head).
class DeepseekV41DsparkCpuModel {
 public:
  DeepseekV41DsparkCpuModel(const DeepseekV41CpuModel& trunk, HostDsparkWeights dspark, bool simulate_act_quant = true)
      : trunk_(trunk), d_(std::move(dspark)), simulate_act_quant_(simulate_act_quant) {
    const DeepseekV41Geometry& g = trunk_.Config().geom;
    rope_sliding_ = PrecomputeRopeTable(g.qk_rope_head_dim, trunk_.MaxSeqLen(), 0, g.rope_theta, g.rope_factor,
                                        g.beta_fast, g.beta_slow);
  }

  bool Loaded() const noexcept { return d_.loaded; }
  const HostDsparkWeights& Weights() const noexcept { return d_; }

  DeepseekV41DsparkCpuState CreateState() const {
    DeepseekV41DsparkCpuState st;
    st.Init(trunk_.Config());
    return st;
  }

  // Updates MTP sliding-window main-KV rings from accepted/prefilled target taps
  // (taps layout: [n_rows, n_taps * hidden_size]).
  void UpdateKvFromTarget(const std::vector<float>& target_taps, int n_rows, DeepseekV41DsparkCpuState& dst) const {
    if (!d_.loaded || n_rows <= 0) return;
    const DeepseekV41Config& cfg = trunk_.Config();
    const DeepseekV41Geometry& g = cfg.geom;
    const int H = g.hidden_size;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int W = g.sliding_window;
    const int n_taps = std::max<int>(1, static_cast<int>(cfg.dspark_target_layer_ids.size()));
    if (target_taps.size() < static_cast<size_t>(n_rows) * static_cast<size_t>(n_taps * H)) {
      throw std::invalid_argument("deepseek_v41 dspark: target_taps buffer too small");
    }
    if (dst.pos + n_rows > trunk_.MaxSeqLen()) {
      throw std::out_of_range("deepseek_v41 dspark: UpdateKvFromTarget exceeds max_seq_len");
    }

    std::vector<float> main_x(static_cast<size_t>(n_rows) * static_cast<size_t>(H));
    for (int t = 0; t < n_rows; ++t) {
      float* mx = main_x.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
      d_.main_proj.ApplyRow(target_taps.data() + static_cast<size_t>(t) * static_cast<size_t>(n_taps * H), mx,
                            /*round_out_bf16=*/true);
      RmsNormBf16(mx, d_.main_norm.data(), H, g.rms_norm_eps, mx);
    }

    std::vector<float> kv(static_cast<size_t>(HD));
    for (size_t m = 0; m < d_.layers.size(); ++m) {
      const HostDsparkLayer& ml = d_.layers[m];
      float* ring = dst.mtp_window_kv_cache[m].data();
      for (int t = 0; t < n_rows; ++t) {
        const int pos = dst.pos + t;
        ml.wkv.ApplyRow(main_x.data() + static_cast<size_t>(t) * static_cast<size_t>(H), kv.data(),
                        /*round_out_bf16=*/true);
        RmsNormBf16(kv.data(), ml.kv_norm.data(), HD, g.rms_norm_eps, kv.data());
        ApplyRopeAdjacentInplace(kv.data() + (HD - RD), RD, rope_sliding_, pos, /*inverse=*/false);
        if (simulate_act_quant_) ActQuantFp8Ue8m0Inplace(kv.data(), HD, 32);
        const int slot = pos % W;
        std::memcpy(ring + static_cast<size_t>(slot) * static_cast<size_t>(HD), kv.data(),
                    static_cast<size_t>(HD) * sizeof(float));
      }
    }
    dst.pos += n_rows;
  }

  // Runs one non-causal DSpark block forward over [seed_token, noise * (block_size - 1)] without mutating dst,
  // applies shared trunk head + sequential markov_head bigram bias + confidence_head.
  DsparkProposal ProposeBlock(int seed_token, const DeepseekV41DsparkCpuState& dst, int max_drafts = 0,
                              float conf_threshold = 0.5f, bool exact_mode = false) const {
    DsparkProposal prop;
    if (!d_.loaded) return prop;
    const DeepseekV41Config& cfg = trunk_.Config();
    const DeepseekV41Geometry& g = cfg.geom;
    const int B_blk = std::max(1, g.dspark_block_size);
    const int k_cap = (max_drafts > 0) ? std::min(max_drafts, B_blk) : B_blk;
    const int p0 = dst.pos;
    if (p0 + B_blk > trunk_.MaxSeqLen()) return prop;

    const int H = g.hidden_size;
    const int HC = g.hc_mult;
    const int NH = g.num_attention_heads;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int QL = g.q_lora_rank;
    const int W = g.sliding_window;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const auto& tw = trunk_.Weights();

    // 1. Embed [seed_token, noise, ..., noise] via trunk embedding and expand to HC streams.
    std::vector<int> blk_ids(static_cast<size_t>(B_blk), g.dspark_noise_token_id);
    blk_ids[0] = seed_token;
    std::vector<float> h(static_cast<size_t>(B_blk) * static_cast<size_t>(HC * H), 0.0f);
    for (int t = 0; t < B_blk; ++t) {
      const int tok = blk_ids[static_cast<size_t>(t)];
      if (tok < 0 || tok >= g.vocab_size) throw std::out_of_range("deepseek_v41 dspark: block token id out of range");
      const float* emb = tw.embed_f32.data() + static_cast<size_t>(tok) * static_cast<size_t>(H);
      for (int c = 0; c < HC; ++c) {
        float* ptr = h.data() + (static_cast<size_t>(t) * static_cast<size_t>(HC) + static_cast<size_t>(c)) *
                                    static_cast<size_t>(H);
        for (int d = 0; d < H; ++d) ptr[d] = RoundBf16(emb[d]);
      }
    }

    std::vector<float> pre_mix(static_cast<size_t>(B_blk) * static_cast<size_t>(HC), 0.0f);
    for (int t = 0; t < B_blk; ++t) pre_mix[static_cast<size_t>(t) * static_cast<size_t>(HC)] = 1.0f;

    std::vector<float> attn_pre(static_cast<size_t>(B_blk * HC)), attn_post(static_cast<size_t>(B_blk * HC)),
        attn_comb(static_cast<size_t>(B_blk * HC * HC));
    std::vector<float> ffn_pre(static_cast<size_t>(B_blk * HC)), ffn_post(static_cast<size_t>(B_blk * HC)),
        ffn_comb(static_cast<size_t>(B_blk * HC * HC));
    std::vector<float> sub_in(static_cast<size_t>(B_blk * H)), sub_out(static_cast<size_t>(B_blk * H));
    std::vector<float> next_h(h.size());

    // 2. Run mtp.0..num_nextn_predict_layers-1 with non-causal block-parallel attention + DSpark MoE.
    for (size_t m = 0; m < d_.layers.size(); ++m) {
      const HostDsparkLayer& ml = d_.layers[m];
      for (int t = 0; t < B_blk; ++t) {
        const float* ht = h.data() + static_cast<size_t>(t) * static_cast<size_t>(HC * H);
        HcMixes(ht, ml.hc_attn_fn.data(), ml.hc_attn_scale.data(), ml.hc_attn_base.data(), HC, H, g.hc_sinkhorn_iters,
                g.hc_eps, g.rms_norm_eps, attn_pre.data() + static_cast<size_t>(t * HC),
                attn_post.data() + static_cast<size_t>(t * HC), attn_comb.data() + static_cast<size_t>(t * HC * HC));
        float* xt = sub_in.data() + static_cast<size_t>(t * H);
        HcPre(ht, pre_mix.data() + static_cast<size_t>(t * HC), HC, H, xt);
        RmsNormBf16(xt, ml.attn_norm.data(), H, g.rms_norm_eps, xt);
      }

      // Non-causal DSpark attention over [last min(W, p0) main-kv rows ++ whole block].
      const int hist = std::min(W, p0);
      const int bank_len = hist + B_blk;
      std::vector<float> kv_bank(static_cast<size_t>(bank_len * HD));
      const float* ring = dst.mtp_window_kv_cache[m].data();
      const int hist_first = p0 - hist;
      for (int i = 0; i < hist; ++i) {
        const int slot = (hist_first + i) % W;
        std::memcpy(kv_bank.data() + static_cast<size_t>(i * HD), ring + static_cast<size_t>(slot * HD),
                    static_cast<size_t>(HD) * sizeof(float));
      }
      std::vector<float> qr(static_cast<size_t>(QL));
      std::vector<float> q(static_cast<size_t>(B_blk * NH * HD));
      for (int t = 0; t < B_blk; ++t) {
        const float* xt = sub_in.data() + static_cast<size_t>(t * H);
        ml.wq_a.ApplyRow(xt, qr.data(), true);
        RmsNormBf16(qr.data(), ml.q_norm.data(), QL, g.rms_norm_eps, qr.data());
        float* qt = q.data() + static_cast<size_t>(t * NH * HD);
        ml.wq_b.ApplyRow(qr.data(), qt, true);
        for (int hd_i = 0; hd_i < NH; ++hd_i) {
          ApplyRopeAdjacentInplace(qt + static_cast<size_t>(hd_i * HD) + (HD - RD), RD, rope_sliding_, p0 + t, false);
        }
        float* kvt = kv_bank.data() + static_cast<size_t>((hist + t) * HD);
        ml.wkv.ApplyRow(xt, kvt, true);
        RmsNormBf16(kvt, ml.kv_norm.data(), HD, g.rms_norm_eps, kvt);
        ApplyRopeAdjacentInplace(kvt + (HD - RD), RD, rope_sliding_, p0 + t, false);
        if (simulate_act_quant_) ActQuantFp8Ue8m0Inplace(kvt, HD, 32);
      }
      std::vector<int> all_idxs(static_cast<size_t>(bank_len));
      std::iota(all_idxs.begin(), all_idxs.end(), 0);
      std::vector<float> attn_o(static_cast<size_t>(NH * HD));
      std::vector<float> o_mid(static_cast<size_t>(g.OTotalRank()));
      const int grp_in = g.OGroupInDim();
      for (int t = 0; t < B_blk; ++t) {
        SparseAttnToken(q.data() + static_cast<size_t>(t * NH * HD), kv_bank.data(), ml.attn_sink.data(),
                        all_idxs.data(), bank_len, NH, HD, attn_scale, attn_o.data());
        for (int hd_i = 0; hd_i < NH; ++hd_i) {
          ApplyRopeAdjacentInplace(attn_o.data() + static_cast<size_t>(hd_i * HD) + (HD - RD), RD, rope_sliding_,
                                   p0 + t, true);
        }
        if (simulate_act_quant_) {
          for (int grp = 0; grp < g.o_groups; ++grp) {
            ActQuantFp8Ue8m0Inplace(attn_o.data() + static_cast<size_t>(grp * grp_in), grp_in, 32);
          }
        }
        for (int grp = 0; grp < g.o_groups; ++grp) {
          ml.wo_a_groups[static_cast<size_t>(grp)].ApplyRow(
              attn_o.data() + static_cast<size_t>(grp * grp_in),
              o_mid.data() + static_cast<size_t>(grp * g.o_lora_rank), true);
        }
        ml.wo_b.ApplyRow(o_mid.data(), sub_out.data() + static_cast<size_t>(t * H), true);
      }

      for (int t = 0; t < B_blk; ++t) {
        HcPost(sub_out.data() + static_cast<size_t>(t * H), h.data() + static_cast<size_t>(t * HC * H),
               attn_post.data() + static_cast<size_t>(t * HC), attn_comb.data() + static_cast<size_t>(t * HC * HC), HC,
               H, next_h.data() + static_cast<size_t>(t * HC * H));
      }
      h.swap(next_h);

      // FFN sub-block (DSpark MoE with d_.n_routed_experts and d_.topk).
      for (int t = 0; t < B_blk; ++t) {
        const float* ht = h.data() + static_cast<size_t>(t * HC * H);
        HcMixes(ht, ml.hc_ffn_fn.data(), ml.hc_ffn_scale.data(), ml.hc_ffn_base.data(), HC, H, g.hc_sinkhorn_iters,
                g.hc_eps, g.rms_norm_eps, ffn_pre.data() + static_cast<size_t>(t * HC),
                ffn_post.data() + static_cast<size_t>(t * HC), ffn_comb.data() + static_cast<size_t>(t * HC * HC));
        float* xt = sub_in.data() + static_cast<size_t>(t * H);
        HcPre(ht, attn_pre.data() + static_cast<size_t>(t * HC), HC, H, xt);
        RmsNormBf16(xt, ml.ffn_norm.data(), H, g.rms_norm_eps, xt);
      }
      RunDsparkMoe(ml, sub_in, B_blk, sub_out);
      for (int t = 0; t < B_blk; ++t) {
        HcPost(sub_out.data() + static_cast<size_t>(t * H), h.data() + static_cast<size_t>(t * HC * H),
               ffn_post.data() + static_cast<size_t>(t * HC), ffn_comb.data() + static_cast<size_t>(t * HC * HC), HC, H,
               next_h.data() + static_cast<size_t>(t * HC * H));
      }
      h.swap(next_h);
      pre_mix.swap(ffn_pre);
    }

    // 3. Final HC collapse (pre_norm for confidence_head) -> final_norm -> shared trunk head -> sequential Markov bias.
    std::vector<float> pre_norm(static_cast<size_t>(B_blk * H));
    std::vector<float> normed(static_cast<size_t>(H));
    std::vector<float> logits(static_cast<size_t>(g.vocab_size));
    std::vector<float> bias(static_cast<size_t>(g.vocab_size), 0.0f);
    std::vector<float> conf_in(static_cast<size_t>(H + g.dspark_markov_rank), 0.0f);

    prop.draft_tokens.reserve(static_cast<size_t>(B_blk));
    prop.confidences.reserve(static_cast<size_t>(B_blk));
    int prev_tok = seed_token;
    bool prefix_ok = true;
    int keep_len = 0;

    for (int t = 0; t < B_blk; ++t) {
      float* pn = pre_norm.data() + static_cast<size_t>(t * H);
      HcPre(h.data() + static_cast<size_t>(t * HC * H), pre_mix.data() + static_cast<size_t>(t * HC), HC, H, pn);
      RmsNormBf16(pn, d_.final_norm.data(), H, g.rms_norm_eps, normed.data());
      tw.head.ApplyRow(normed.data(), logits.data(), /*round_out_bf16=*/false);

      const float* m_emb = nullptr;
      if (g.dspark_markov_rank > 0 && !d_.markov_w1.empty()) {
        m_emb = d_.markov_w1.data() + static_cast<size_t>(prev_tok) * static_cast<size_t>(g.dspark_markov_rank);
        d_.markov_w2.ApplyRow(m_emb, bias.data(), /*round_out_bf16=*/false);
        for (int v = 0; v < g.vocab_size; ++v) logits[static_cast<size_t>(v)] += bias[static_cast<size_t>(v)];
      }
      int best = 0;
      float best_v = -std::numeric_limits<float>::infinity();
      for (int v = 0; v < g.vocab_size; ++v) {
        const float lv = logits[static_cast<size_t>(v)];
        if (lv > best_v) {
          best_v = lv;
          best = v;
        }
      }
      prop.draft_tokens.push_back(best);
      prev_tok = best;

      float conf = 1.0f;
      if (d_.has_confidence) {
        std::memcpy(conf_in.data(), pn, static_cast<size_t>(H) * sizeof(float));
        if (m_emb) {
          std::memcpy(conf_in.data() + H, m_emb, static_cast<size_t>(g.dspark_markov_rank) * sizeof(float));
        } else {
          std::fill(conf_in.begin() + H, conf_in.end(), 0.0f);
        }
        float c_logit = 0.0f;
        d_.confidence_proj.ApplyRow(conf_in.data(), &c_logit, /*round_out_bf16=*/false);
        conf = 1.0f / (1.0f + std::exp(-c_logit));
      }
      prop.confidences.push_back(conf);
      if (prefix_ok && conf >= conf_threshold) ++keep_len;
      else prefix_ok = false;
    }

    prop.confidence_keep_len = exact_mode ? k_cap : std::min(k_cap, keep_len);
    if (static_cast<int>(prop.draft_tokens.size()) > k_cap) {
      prop.draft_tokens.resize(static_cast<size_t>(k_cap));
      prop.confidences.resize(static_cast<size_t>(k_cap));
    }
    return prop;
  }

  void UpdateKvFromTargetBatched(const std::vector<Dsv41HostDsparkUpdateSlot>& slots) const {
    if (!d_.loaded || slots.empty()) return;
    const DeepseekV41Config& cfg = trunk_.Config();
    const DeepseekV41Geometry& g = cfg.geom;
    const int n_taps = std::max<int>(1, static_cast<int>(cfg.dspark_target_layer_ids.size()));
    for (size_t b = 0; b < slots.size(); ++b) {
      const auto& s = slots[b];
      if (!s.state) throw std::invalid_argument("deepseek_v41 dspark: null state in batched KV update");
      for (size_t prev = 0; prev < b; ++prev) {
        if (slots[prev].state == s.state) {
          throw std::invalid_argument("deepseek_v41 dspark: duplicate state pointer in batched KV update");
        }
      }
      if (s.n_rows < 0) throw std::invalid_argument("deepseek_v41 dspark: negative n_rows in batched KV update");
      if (s.n_rows == 0) continue;
      if (!s.target_taps ||
          s.target_taps->size() < static_cast<size_t>(s.n_rows) * static_cast<size_t>(n_taps * g.hidden_size)) {
        throw std::invalid_argument("deepseek_v41 dspark: target_taps buffer too small");
      }
      if (s.state->pos < 0 || s.state->pos > trunk_.MaxSeqLen() || s.n_rows > trunk_.MaxSeqLen() - s.state->pos) {
        throw std::out_of_range("deepseek_v41 dspark: UpdateKvFromTargetBatched exceeds max_seq_len");
      }
    }
    for (const auto& s : slots) {
      if (s.n_rows > 0) UpdateKvFromTarget(*s.target_taps, s.n_rows, *s.state);
    }
  }

  std::vector<DsparkProposal> ProposeBlockBatch(const std::vector<int>& seed_tokens,
                                                const std::vector<const DeepseekV41DsparkCpuState*>& states,
                                                const std::vector<int>& max_drafts, float conf_threshold = 0.5f,
                                                bool exact_mode = false) const {
    if (seed_tokens.size() != states.size() || seed_tokens.size() != max_drafts.size()) {
      throw std::invalid_argument("deepseek_v41 dspark: ProposeBlockBatch argument size mismatch");
    }
    const size_t C = seed_tokens.size();
    std::vector<DsparkProposal> out(C);
    if (!d_.loaded || C == 0u) return out;
    for (size_t b = 0; b < C; ++b) {
      if (!states[b]) throw std::invalid_argument("deepseek_v41 dspark: null state in ProposeBlockBatch");
      out[b] = ProposeBlock(seed_tokens[b], *states[b], max_drafts[b], conf_threshold, exact_mode);
    }
    return out;
  }

 private:
  void RunDsparkMoe(const HostDsparkLayer& ml, const std::vector<float>& x, int seqlen, std::vector<float>& out) const {
    const DeepseekV41Config& cfg = trunk_.Config();
    const DeepseekV41Geometry& g = cfg.geom;
    const int H = g.hidden_size;
    const int I = g.moe_intermediate_size;
    const int buf_I = std::max(I, I * std::max(1, g.n_shared_experts));
    const int E = d_.n_routed_experts;
    const int K = d_.topk;

    std::vector<float> logits(static_cast<size_t>(E));
    std::vector<float> scores(static_cast<size_t>(E));
    std::vector<float> gate_buf(static_cast<size_t>(buf_I)), up_buf(static_cast<size_t>(buf_I)),
        act_buf(static_cast<size_t>(buf_I));
    std::vector<float> exp_out(static_cast<size_t>(H)), acc(static_cast<size_t>(H));

    auto run_ex = [&](const HostExpert& ex, const float* xt, float rw, bool has_w, float* dst) {
      const int ex_I = ex.w1.out_dim;
      if (ex_I <= 0 || ex_I > buf_I || ex.w3.out_dim != ex_I || ex.w2.in_dim != ex_I) {
        throw std::invalid_argument("deepseek_v41 dspark: expert intermediate dimension mismatch");
      }
      ex.w1.ApplyRow(xt, gate_buf.data(), true);
      ex.w3.ApplyRow(xt, up_buf.data(), true);
      for (int i = 0; i < ex_I; ++i) {
        float gv = gate_buf[static_cast<size_t>(i)];
        float uv = up_buf[static_cast<size_t>(i)];
        if (g.swiglu_limit > 0.0f) {
          uv = std::clamp(uv, -g.swiglu_limit, g.swiglu_limit);
          gv = std::min(gv, g.swiglu_limit);
        }
        float mid = (gv / (1.0f + std::exp(-gv))) * uv;
        if (has_w) mid *= rw;
        act_buf[static_cast<size_t>(i)] = RoundBf16(mid);
      }
      ex.w2.ApplyRow(act_buf.data(), dst, true);
    };

    for (int t = 0; t < seqlen; ++t) {
      const float* xt = x.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
      ml.gate_proj.ApplyRow(xt, logits.data(), false);
      if (g.gate_temp != 1.0f) {
        const float inv_t = 1.0f / g.gate_temp;
        for (int e = 0; e < E; ++e) logits[static_cast<size_t>(e)] *= inv_t;
      }
      if (cfg.scoring_func == "softmax") {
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
      } else if (cfg.scoring_func == "sigmoid") {
        for (int e = 0; e < E; ++e) {
          scores[static_cast<size_t>(e)] = 1.0f / (1.0f + std::exp(-logits[static_cast<size_t>(e)]));
        }
      } else {
        for (int e = 0; e < E; ++e) {
          const float z = logits[static_cast<size_t>(e)];
          const float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
          scores[static_cast<size_t>(e)] = std::sqrt(std::max(sp, 0.0f));
        }
      }
      std::vector<int> order(static_cast<size_t>(E));
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
        const float sa = scores[static_cast<size_t>(a)] + ml.gate_bias[static_cast<size_t>(a)];
        const float sb = scores[static_cast<size_t>(b)] + ml.gate_bias[static_cast<size_t>(b)];
        const bool na = std::isnan(sa);
        const bool nb = std::isnan(sb);
        if (na != nb) return !na;
        if (na) return a < b;
        return (sa != sb) ? (sa > sb) : (a < b);
      });
      std::vector<float> weights(static_cast<size_t>(K));
      float wsum = 0.0f;
      for (int k = 0; k < K; ++k) {
        weights[static_cast<size_t>(k)] = scores[static_cast<size_t>(order[static_cast<size_t>(k)])];
        wsum += weights[static_cast<size_t>(k)];
      }
      if (g.norm_topk_prob && K > 1) {
        for (int k = 0; k < K; ++k) weights[static_cast<size_t>(k)] /= (wsum + 1e-20f);
      }
      for (int k = 0; k < K; ++k) weights[static_cast<size_t>(k)] *= g.routed_scaling_factor;

      std::fill(acc.begin(), acc.end(), 0.0f);
      for (int k = 0; k < K; ++k) {
        run_ex(ml.experts[static_cast<size_t>(order[static_cast<size_t>(k)])], xt, weights[static_cast<size_t>(k)], true,
               exp_out.data());
        for (int d = 0; d < H; ++d) acc[static_cast<size_t>(d)] += exp_out[static_cast<size_t>(d)];
      }
      if (g.n_shared_experts > 0) {
        run_ex(ml.shared_expert, xt, 1.0f, false, exp_out.data());
        for (int d = 0; d < H; ++d) acc[static_cast<size_t>(d)] += exp_out[static_cast<size_t>(d)];
      }
      float* dst = out.data() + static_cast<size_t>(t * H);
      for (int d = 0; d < H; ++d) dst[d] = RoundBf16(acc[static_cast<size_t>(d)]);
    }
  }

  const DeepseekV41CpuModel& trunk_;
  HostDsparkWeights d_;
  bool simulate_act_quant_ = true;
  RopeTable rope_sliding_;
};

}  // namespace crucible::deepseekv41
