// The dry run and the device constructors use the same aligned offsets. This file needs no HIP runtime.
#pragma once
#include "../../layers/moe_routing_config.h"
#include "config.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace crucible::glm5next {
inline constexpr size_t kGpuWeightAlign = 256;
// MALL-resident K=6 FP16 decode-copy strip cap: 16 MiB (< 32 MiB gfx1151 MALL) so wide K=6 linears
// (kda.qkv_proj 4096->24576 -> O_strip=2048, mla.o_proj 16384->4096 -> O_strip=512) decode once per strip
// into MALL and consume via HalfGemmOutKernel<1> with zero DRAM write-back spill!
inline constexpr size_t kGlm5NextHalfCopyMaxBytes = 16u * 1024u * 1024u;
inline constexpr size_t kGlm5NextHalfCopyMaxElems = kGlm5NextHalfCopyMaxBytes / sizeof(uint16_t);
inline constexpr int kGlm5NextDefaultMlaPrefillChunk = 1024;

inline size_t CheckedAddBytes(size_t a, size_t b) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    throw std::overflow_error("glm5next: byte size addition overflow");
  }
  return a + b;
}

inline size_t CheckedMulBytes(size_t a, size_t b) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error("glm5next: byte size multiplication overflow");
  }
  return a * b;
}

inline size_t CheckedMul3(size_t a, size_t b, size_t c) {
  return CheckedMulBytes(CheckedMulBytes(a, b), c);
}

inline size_t CheckedMul4(size_t a, size_t b, size_t c, size_t d) {
  return CheckedMulBytes(CheckedMul3(a, b, c), d);
}

inline size_t CheckedAlignUp(size_t n, size_t align) {
  if (align == 0 || (align & (align - 1)) != 0) {
    throw std::invalid_argument("glm5next: alignment must be a power of two");
  }
  return CheckedAddBytes(n, align - 1) & ~(align - 1);
}

inline size_t Align256(size_t n) { return CheckedAlignUp(n, kGpuWeightAlign); }

inline size_t CeilDiv(size_t num, size_t den) {
  if (den == 0) throw std::invalid_argument("glm5next: division by zero");
  return num == 0 ? 0 : (1 + (num - 1) / den);
}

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
inline constexpr int kGlm5NextMoeChunkRoutes = kGlm5NextMoeChunkTokens * 8;

inline int Glm5NextMaxThinkingTopK(const Glm5NextGeometry& g) {
  if (g.first_k_dense_replace >= g.num_hidden_layers || g.n_routed_experts <= 0 ||
      g.n_routed_experts > kMoeMaxExperts || g.n_group <= 0 || g.n_group > kMoeMaxGroups) return 0;
  return std::min(kMaxRuntimeMoeTopK, (g.n_routed_experts / g.n_group) * g.topk_group);
}

// Preserve the original launch shape for each active k, even when the allocation can fit a wider route.
struct Glm5NextMoeRoute {
  int top_k = 0;
  bool alpha_norm = false;
  bool operator==(const Glm5NextMoeRoute&) const = default;

  int ChunkTokens(int rows) const {
    return std::min(rows, std::max(1, kGlm5NextMoeChunkRoutes / std::max(8, top_k)));
  }

  size_t Fp32PartTk(int rows) const {
    return std::max(size_t(ChunkTokens(rows)) * top_k / 2, size_t(std::min(rows, 16)) * top_k * 2);
  }
};

inline constexpr int kGlm5NextMlaPrefillChunk = kGlm5NextDefaultMlaPrefillChunk;  // 1024 (cuts W_uk/W_uv DRAM reads 4x!)
inline constexpr int kGlm5NextDsaScoreBatch = 64;

// Adjacent queries access the same pool IDs. Offset their LPDDR5X banks on 4 KiB strides.
inline constexpr size_t DsaScorePitch(size_t blocks) {
  constexpr size_t page = 4096 / sizeof(float);
  constexpr size_t limit = (4u << 20) / sizeof(float);
  return blocks && blocks < limit && blocks % page == 0 ? blocks + 256 / sizeof(float) : blocks;
}

#if defined(__HIPCC__) || defined(__HIP__)
#define GLM5_DSA_HD __host__ __device__
#else
#define GLM5_DSA_HD
#endif

struct DsaPrefillPlan {
  size_t stride;
  int batch;
  bool expand;
};

inline DsaPrefillPlan PlanDsaPrefill(const Glm5NextGeometry& g, int max_rows, int rows, int keys, bool fast_flash) {
  const size_t pitch = DsaScorePitch(CeilDiv(size_t(keys), size_t(g.index_kpool)));
  constexpr int standard = kGlm5NextDsaScoreBatch;
  if (rows <= standard || keys <= g.index_topk || g.index_kpool != 4 || g.index_topk != 2048 ||
      !g.index_kpool_always_select_tail) return {pitch, standard, false};

  // MLA and KDA run serially. Scores, aligned IDs and counts share the idle convolution
  // buffer. Expanding all FP8 rows into the other buffer is optional, even for a full batch.
  constexpr int large = 512;
  const size_t capacity = size_t(max_rows) * 3 * g.KdaProjWidth();
  const size_t per_query = pitch + DsaSelectionStride(g.index_topk, g.index_kpool) + 1;
  int batch = large;
  while (batch > standard && (batch > rows || batch * per_query > capacity)) batch /= 2;
  const bool expand = fast_flash && batch == large && size_t(keys) * g.kv_lora_rank <= 2 * capacity;
  return {pitch, batch, expand};
}

// The original 256-thread launch is also used by the short-context IU4 tests.
inline constexpr int kDsaPrefillMaxKeys = 32768;
struct DsaPools {
  int complete, ranked, tail;
  constexpr bool Fits() const { return ranked >= 0; }
};

// The trunk index stops at indexed. Draft KV can extend farther. Each complete
// pool in that suffix takes one ranking slot. The final partial pool is extra.
constexpr DsaPools PlanDsaPools(int visible, int indexed, int pool, int budget, bool partial) {
  const int complete = std::min(visible, indexed) / pool;
  const int forced = visible / pool - complete;
  return {complete, budget / pool - forced, forced * pool + (partial ? visible % pool : 0)};
}

struct DsaPoolLaunch {
  int threads, items;
};

constexpr DsaPoolLaunch DsaPoolShape(int tokens) {
  const int pools = tokens / 4;  // A partial pool never participates in the radix passes.
  if (pools <= 256 * 32) return {256, 32};
  if (pools <= 512 * 32) return {512, 32};
  if (pools <= 1024 * 32) return {1024, 32};
  if (pools <= 1024 * 64) return {1024, 64};
  return {0, 0};
}

struct DsaWaveTile {
  int begin, end;
  GLM5_DSA_HD constexpr DsaWaveTile(int pools, int threads, int wave) {
    const int span = ((pools + threads - 1) / threads) * 32;
    begin = wave * span;
    end = begin + span < pools ? begin + span : pools;
  }
  GLM5_DSA_HD constexpr int Count(int lane) const {
    return end > begin + lane ? (end - begin - lane + 31) / 32 : 0;
  }
};

GLM5_DSA_HD constexpr uint32_t DsaFloatToOrderKey(float f) {
  const auto bits = __builtin_bit_cast(uint32_t, f);
  const auto magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) return 0;  // NaNs rank below negative infinity.
  if (!magnitude) return 0x80000000u;     // Both zero signs tie.
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

struct DsaRadixCut {
  unsigned key, remaining;

  // Only the bin containing the requested rank advances the shared cutoff.
  GLM5_DSA_HD constexpr bool Advance(unsigned bin, int shift, unsigned inclusive, unsigned count) {
    if (inclusive < remaining || inclusive - count >= remaining) return false;
    key |= bin << shift;
    remaining -= inclusive - count;
    return true;
  }
};

struct DsaRollbackBlocks {
  int first;
  int count;
};

// pos is the next write, not the last token. Earlier blocks can belong to a shared page.
// Include the anchor and all drafts, but never clamp extra copies onto the last block.
GLM5_DSA_HD constexpr DsaRollbackBlocks DsaRollbackRange(int pos, int max_ctx, int kpool, int max_drafts) {
  const int first = pos / kpool;
  if (pos >= max_ctx) return {first, 0};
  const int last = max_drafts < max_ctx - pos ? pos + max_drafts : max_ctx - 1;
  return {first, last / kpool - first + 1};
}

#undef GLM5_DSA_HD

inline constexpr int kGlm5NextMaxMoeTasksPerBucket = 36864;
inline constexpr int kGlm5NextMoeTaskBuckets = 6;  // [0:guh_lo, 1:guh_hi, 2:gui, 3:dnh_lo, 4:dnh_hi, 5:dni]
inline constexpr int kGlm5NextMaxMoeTasks = kGlm5NextMoeTaskBuckets * kGlm5NextMaxMoeTasksPerBucket;

struct Glm5NextRollbackLayout {
  static constexpr int kMaxDraftTokens = 15;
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
  // Step-0 KDA snapshots + lightweight per-step KDA replay inputs (t = 1..max_drafts_cap-1) + per-step MLA snapshots:
  // Supports zero-trunk-replay partial-rejection rollback up to k = 15 (T = 16) in 245 MiB/slot (smaller than old k=3)!
  size_t verify_snap_offset = 0;
  size_t verify_kda_replay_offset = 0;
  size_t verify_mla_offset = 0;
  size_t verify_mla_step_stride = 0;
  size_t kda_raw_qkv_bytes = 0;
  size_t kda_raw_qkv_stride = 0;
  size_t kda_vec_bytes = 0;
  size_t kda_vec_stride = 0;
  size_t kda_beta_bytes = 0;
  size_t kda_replay_step_stride = 0;
  size_t per_kda_replay_bytes = 0;
  int max_drafts_cap = kMaxDraftTokens;
  int replay_steps = kMaxDraftTokens - 1;
  int kda_conv_kernel = 4;
  int kda_num_heads = 0;
  int kda_head_dim = 0;
  int kpool = 4;
  int n_saved_blocks = 5;
  int idx_dim = 0;
  bool save_mtp_idx = false;
  std::vector<size_t> kda_layers;
  std::vector<size_t> mla_layers;
  std::vector<int> layer_to_kda_idx;
  std::vector<int> layer_to_mla_idx;

  Glm5NextRollbackLayout() = default;
  explicit Glm5NextRollbackLayout(const Glm5NextConfig& cfg, int max_drafts = kMaxDraftTokens) {
    const auto& g = cfg.geom;
    max_drafts_cap = std::clamp(max_drafts, 1, kMaxDraftTokens);
    replay_steps = std::max(0, max_drafts_cap - 1);
    kda_conv_kernel = std::max(1, g.kda_short_conv_kernel);
    kda_num_heads = g.kda_num_heads;
    kda_head_dim = g.kda_head_dim;
    kpool = std::max(1, g.index_kpool);
    // Worst alignment: the anchor occupies the last lane and all drafts start in the next block.
    n_saved_blocks = 1 + static_cast<int>(CeilDiv(max_drafts_cap, kpool));
    idx_dim = g.index_head_dim;
    const size_t kw = static_cast<size_t>(g.KdaProjWidth());
    conv_bytes = CheckedMul3(static_cast<size_t>(std::max(0, g.kda_short_conv_kernel - 1)),
                             CheckedMulBytes(3u, kw), sizeof(float));
    state_bytes = CheckedMul4(static_cast<size_t>(g.kda_num_heads), static_cast<size_t>(g.kda_head_dim),
                              static_cast<size_t>(g.kda_head_dim), sizeof(uint16_t));
    kda_raw_qkv_bytes = CheckedMul3(3u, kw, sizeof(float));
    kda_raw_qkv_stride = Align256(kda_raw_qkv_bytes);
    kda_vec_bytes = CheckedMulBytes(kw, sizeof(float));
    kda_vec_stride = Align256(kda_vec_bytes);
    kda_beta_bytes = CheckedMulBytes(static_cast<size_t>(g.kda_num_heads), sizeof(float));
    kda_replay_step_stride = CheckedAddBytes(CheckedMulBytes(3u, kda_vec_stride), Align256(kda_beta_bytes));
    per_kda_replay_bytes = CheckedMulBytes(static_cast<size_t>(replay_steps),
                                           CheckedAddBytes(kda_raw_qkv_stride, kda_replay_step_stride));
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
    verify_kda_replay_offset = CheckedAddBytes(verify_snap_offset, kda_tot);
    verify_mla_offset = CheckedAddBytes(verify_kda_replay_offset,
                                        CheckedMulBytes(kda_layers.size(), per_kda_replay_bytes));
    verify_mla_step_stride = trunk_mla_tot;
    total_bytes = CheckedAddBytes(verify_mla_offset,
                                  CheckedMulBytes(static_cast<size_t>(max_drafts_cap), verify_mla_step_stride));
  }
};

struct Glm5NextWorkspaceLayout {
  size_t total_bytes, max_blocks, max_io, max_non_vocab_io, M;
  size_t exl3_partial_elems, xh_packed_elems, half_copy_elems, moe_fp32_part_tk_cap;
  int exl3_r, half_desc_max_items, d_tokens_cap, d_argmax_prob_cap;
  int moe_top_k_cap, moe_chunk_tokens, mla_prefill_chunk, streams_f32_rows, dsa_sel_stride;
  bool streams_f32_full;
  size_t o_tok, o_argmax, o_argmax_p, o_sa, o_sb, o_hpre, o_hpost;
  size_t o_hres, o_mhc_p, o_mhc_r, o_sin, o_snorm, o_sout, o_plh;
  size_t o_mtph, o_mtpdh, o_kqkv, o_kqkv_c, o_kfa, o_kf, o_kga;
  size_t o_kg, o_kb, o_kld, o_kout, o_mq_lo, o_mq, o_mckv;
  size_t o_mqabs, o_molat, o_mout, o_dq, o_dw, o_dk, o_dg;
  size_t o_dto, o_dbs, o_drad, o_dsel, o_dns, o_dselb, o_dnsb;
  size_t o_pos, o_qpos, o_rlog, o_tkid, o_tkw, o_mg, o_mu;
  size_t o_mmid, o_mxhg, o_mxhu, o_mpartg, o_mpartu, o_mxhd, o_mpartd;
  size_t o_mtor, o_meor, o_mrot, o_mtasks, o_mtcnts, o_mdedup_b, o_mdedup_n;
  size_t o_msh, o_mcat, o_cw, o_log, o_exh, o_exhp, o_ehc;
  size_t o_ehd, o_epart, o_edone;

  Glm5NextWorkspaceLayout(const Glm5NextConfig& cfg, int max_r, int max_ctx, int max_kda_rank,
                          int max_logit_rows, bool exact) {
    const auto& g = cfg.geom;
    if (!g.IsValid() || max_ctx <= 0 || max_kda_rank <= 0 || max_r <= 0 || max_logit_rows <= 0 ||
        max_logit_rows > max_r) {
      throw std::invalid_argument("glm5next: invalid workspace dimensions");
    }
    if (g.first_k_dense_replace < g.num_hidden_layers && !Glm5NextMaxThinkingTopK(g)) {
      throw std::invalid_argument("glm5next: checkpoint exceeds the MoE router's expert or group capacity");
    }
    const size_t R = static_cast<size_t>(max_r);
    const size_t H = static_cast<size_t>(g.hidden_size);
    M = static_cast<size_t>(g.mhc ? g.hc_mult : 1);
    const size_t kw = static_cast<size_t>(g.KdaProjWidth());
    const size_t max_inter = std::max(size_t(g.intermediate_size),
        CheckedMulBytes(size_t(std::max(1, g.n_shared_experts)), size_t(g.moe_intermediate_size)));
    max_blocks = CeilDiv(size_t(max_ctx), size_t(g.index_kpool));
    max_non_vocab_io = std::max({H, 3u * kw, static_cast<size_t>(g.MlaQWidth()),
                                        static_cast<size_t>(g.MlaVWidth()), static_cast<size_t>(g.IndexerQWidth()),
                                        max_inter, 2u * H});
    if (cfg.has_vision) {
      const auto& v = cfg.vision;
      if (!v.IsValid()) throw std::invalid_argument("glm5next: invalid vision workspace geometry");
      max_non_vocab_io = std::max({max_non_vocab_io, static_cast<size_t>(v.hidden_size),
                                   3u * size_t(v.hidden_size), static_cast<size_t>(v.MergedWidth()),
                                   static_cast<size_t>(v.intermediate_size), static_cast<size_t>(v.out_hidden_size),
                                   static_cast<size_t>(v.projection_intermediate_size)});
    }
    max_io = std::max(max_non_vocab_io, static_cast<size_t>(g.vocab_size));
    const size_t io_blocks = Align256(max_io) / 128 + 2;
    exl3_r = std::min(max_r, 384);
    exl3_partial_elems = std::max(
        CheckedMulBytes(static_cast<size_t>(exl3_r), max_non_vocab_io),
        CheckedMulBytes(static_cast<size_t>(max_logit_rows), static_cast<size_t>(g.vocab_size)));
    // Reserve all router rows at maximum k. Smaller k can use a larger chunk, so do not round
    // grouped storage down to a multiple of the widest k. The Rust UMA estimate uses the same cap.
    moe_top_k_cap = std::max({1, g.num_experts_per_tok, g.NativeTopK(),
                              std::min(g.n_routed_experts, kMaxRuntimeMoeTopK)});
    const size_t moe_k = size_t(moe_top_k_cap);
    moe_chunk_tokens = Glm5NextMoeRoute{g.num_experts_per_tok}.ChunkTokens(max_r);
    mla_prefill_chunk = std::min(max_r, kGlm5NextMlaPrefillChunk);
    const size_t moe_tk = std::min(R * moe_k, size_t(kGlm5NextMoeChunkRoutes));
    const size_t moe_i = static_cast<size_t>(std::max(1, g.moe_intermediate_size));
    const size_t mhc_out = 2u * M + M * M;

    size_t off = 0;
    auto bump = [&](size_t bytes) -> size_t {
      const size_t cur = off;
      off = CheckedAddBytes(off, Align256(bytes));
      return cur;
    };

    const size_t tok_cap = std::max<size_t>(R, 128u);
    const size_t argmax_cap = std::max<size_t>(static_cast<size_t>(max_logit_rows), 128u);
    d_tokens_cap = static_cast<int>(tok_cap);
    d_argmax_prob_cap = static_cast<int>(argmax_cap);
    o_tok = bump(tok_cap * sizeof(int));
    o_argmax = bump(argmax_cap * sizeof(int));
    o_argmax_p = bump(argmax_cap * sizeof(float));
    // In default mode (!CRUCIBLE_EXACT), prefill (T >= 16) uses clamped IEEE-754 RNE FP16 mHC streams while decode
    // and batched verify stay FP32; size streams_a/b to cover max(R FP16 rows, max(16, max_logit_rows) FP32 rows)
    // so batched decode/verify never overflow for any max_r while freeing 134 MiB (2K) / 268 MiB (4K) RAM!
    const size_t min_f32_rows = std::max<size_t>(16u, static_cast<size_t>(max_logit_rows));
    streams_f32_full = (exact || !g.mhc || M != 4u || (H & 3u) != 0u || R <= min_f32_rows);
    const size_t stream_bytes =
        streams_f32_full
            ? (R * M * H * sizeof(float))
            : std::max(R * M * H * sizeof(uint16_t), min_f32_rows * M * H * sizeof(float));
    streams_f32_rows = (M > 0u && H > 0u) ? static_cast<int>(stream_bytes / (M * H * sizeof(float))) : 0;
    o_sa = bump(stream_bytes);
    o_sb = bump(stream_bytes);
    o_hpre = bump(R * M * sizeof(float));
    o_hpost = bump(R * M * sizeof(float));
    o_hres = bump(R * M * M * sizeof(float));
    o_mhc_p = bump(2u * R * mhc_out * sizeof(float));
    o_mhc_r = bump(CheckedMulBytes(R, sizeof(float)));
    o_sin = bump(CheckedMul3(R, H, sizeof(float)));
    o_snorm = bump(CheckedMul3(R, H, sizeof(float)));
    o_sout = bump(CheckedMul3(R, H, sizeof(float)));
    o_plh = bump(static_cast<size_t>(max_logit_rows) * H * sizeof(float));
    o_mtph = bump(CheckedMul3(R, H, sizeof(float)));
    o_mtpdh = bump(H * sizeof(float));

    o_kqkv = bump(R * 3 * kw * sizeof(float));
    o_kqkv_c = bump(R * 3 * kw * sizeof(float));
    o_kfa = bump(R * static_cast<size_t>(max_kda_rank) * sizeof(float));
    o_kf = bump(R * kw * sizeof(float));
    o_kga = bump(R * static_cast<size_t>(max_kda_rank) * sizeof(float));
    o_kg = bump(R * kw * sizeof(float));
    o_kb = bump(R * static_cast<size_t>(g.kda_num_heads) * sizeof(float));
    o_kld = bump(R * kw * sizeof(float));
    o_kout = bump(R * kw * sizeof(float));

    o_mq_lo = bump(R * static_cast<size_t>(g.q_lora_rank) * sizeof(float));
    o_mq = bump(R * static_cast<size_t>(g.MlaQWidth()) * sizeof(float));
    o_mckv = bump(R * static_cast<size_t>(g.kv_lora_rank) * sizeof(float));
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
    o_mqabs = bump(mqabs_bytes);
    o_molat = bump(molat_bytes);
    o_mout = bump(R * static_cast<size_t>(g.MlaVWidth()) * sizeof(float));
    o_dq = bump(R * static_cast<size_t>(g.IndexerQWidth()) * sizeof(float));
    o_dw = bump(R * static_cast<size_t>(g.index_n_heads) * sizeof(float));
    o_dk = bump(R * static_cast<size_t>(g.index_head_dim) * sizeof(float));
    o_dg = bump(R * static_cast<size_t>(g.index_head_dim) * sizeof(float));
    o_dto = bump(static_cast<size_t>(g.index_head_dim) * sizeof(float));
    o_dbs = bump(static_cast<size_t>(kGlm5NextDsaScoreBatch) * max_blocks * sizeof(float));
    // Reserve 4 KiB (>= sizeof(Glm5NextDsaRadixScratch) = 3,088 B) without pulling kernel headers into gpu_state.h.
    o_drad = bump(4096u);
    dsa_sel_stride = DsaSelectionStride(g.index_topk, g.index_kpool);
    const size_t sel_bytes = static_cast<size_t>(dsa_sel_stride) * sizeof(int);
    o_dsel = bump(sel_bytes);
    o_dns = bump(sizeof(int));
    o_dselb = bump(static_cast<size_t>(kGlm5NextDsaScoreBatch) * sel_bytes);
    o_dnsb = bump(static_cast<size_t>(kGlm5NextDsaScoreBatch) * sizeof(int));
    o_pos = bump(R * sizeof(int));
    o_qpos = bump(R * static_cast<size_t>(g.index_n_heads) * sizeof(int));

    o_rlog = bump(R * static_cast<size_t>(std::max(1, g.n_routed_experts)) * sizeof(float));
    o_tkid = bump(R * moe_k * sizeof(int));
    o_tkw = bump(R * moe_k * sizeof(float));
    o_mg = bump(CheckedMul3(R, max_inter, sizeof(float)));
    o_mu = bump(CheckedMul3(R, max_inter, sizeof(float)));
    o_mmid = bump(CheckedMul3(R, max_inter, sizeof(float)));
    o_mxhg = bump(CheckedMul3(moe_tk, H, sizeof(uint16_t)));
    o_mxhu = bump(CheckedMul3(moe_tk, H, sizeof(uint16_t)));
    const size_t decode_tk = size_t(std::min(max_r, 16)) * moe_k;
    moe_fp32_part_tk_cap = std::max(moe_tk / 2u, decode_tk * 2u);
    o_mpartg = bump(std::max(CheckedMul3(moe_tk, moe_i, sizeof(uint16_t)), CheckedMul3(decode_tk, moe_i, 2u * sizeof(float))));
    o_mpartu = bump(std::max(CheckedMul3(moe_tk, moe_i, sizeof(uint16_t)), CheckedMul3(decode_tk, moe_i, 2u * sizeof(float))));
    o_mxhd = bump(CheckedMul3(moe_tk, moe_i, sizeof(uint16_t)));
    o_mpartd = bump(std::max(CheckedMul3(moe_tk, H, sizeof(uint16_t)), CheckedMul3(decode_tk, H, 2u * sizeof(float))));
    o_mtor = bump(moe_tk * sizeof(int));
    o_meor = bump(moe_tk * sizeof(int));
    o_mrot = bump(moe_tk * sizeof(int));
    o_mtasks = bump(static_cast<size_t>(kGlm5NextMaxMoeTasks) * sizeof(Glm5NextMoeWmmaTask));
    o_mtcnts = bump((static_cast<size_t>(kGlm5NextMoeTaskBuckets) + 2u * kMoeMaxExperts) * sizeof(int));
    o_mdedup_b = bump(static_cast<size_t>(kGlm5NextMoeDedupMaxBuckets) * sizeof(Glm5NextMoeDedupBucket));
    o_mdedup_n = bump(sizeof(int));
    o_msh = bump(CheckedMul3(R, H, sizeof(float)));
    o_mcat = bump(R * 2 * H * sizeof(float));
    o_cw = bump(M * sizeof(float));
    o_log = bump(static_cast<size_t>(max_logit_rows) * static_cast<size_t>(g.vocab_size) * sizeof(float));

    xh_packed_elems = std::max(
        CheckedMulBytes(static_cast<size_t>(exl3_r), max_non_vocab_io),
        CheckedMulBytes(R, std::max<size_t>(H, static_cast<size_t>(g.MlaVWidth()))));
    const size_t max_full_mat_elems = std::max({CheckedMulBytes(H, 3u * kw),
                                                CheckedMulBytes(static_cast<size_t>(g.MlaVWidth()), H),
                                                CheckedMulBytes(H, max_inter)});
    // Cap half_copy to 16 MiB (< 32 MiB MALL!) so K=6 strip decoding stays 100% MALL-resident & saves 176 MiB RAM!
    half_copy_elems =
        (max_r >= 512) ? std::min(kGlm5NextHalfCopyMaxElems, max_full_mat_elems) : 0u;
    half_desc_max_items = (half_copy_elems > 0u) ? 8192 : 0;
    const size_t half_desc_bytes =
        (half_desc_max_items > 0) ? (4096u + static_cast<size_t>(half_desc_max_items) * 32u) : 0u;

    o_exh = bump(CheckedMul3(size_t(exl3_r), max_non_vocab_io, sizeof(uint16_t)));
    o_exhp = bump(CheckedMulBytes(xh_packed_elems, sizeof(uint16_t)));
    o_ehc = (half_copy_elems > 0u) ? bump(half_copy_elems * sizeof(uint16_t)) : 0u;
    o_ehd = (half_desc_bytes > 0u) ? bump(half_desc_bytes) : 0u;
    o_epart = bump(CheckedMulBytes(exl3_partial_elems, sizeof(float)));
    o_edone = bump(io_blocks * sizeof(unsigned));

    total_bytes = off;
  }
};

// Allow up to 16 logit rows even at slots == 1 (unlocks k <= 15 stacked lookup / MTP-7) while keeping 4x256K unchanged.
inline int Glm5NextLogitRows(int slots) { return std::max(16, 4 * std::clamp(slots, 1, 8)); }
inline int Glm5NextWorkspaceRows(int slots, int prefill) {
  return std::max({16, prefill, Glm5NextLogitRows(slots)});
}
}  // namespace crucible::glm5next
