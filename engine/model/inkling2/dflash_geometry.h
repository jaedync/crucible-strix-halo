// Inkling 2 Mini DFlash 2 drafter geometry (incoai/Inkling-2-Mini-DFlash2, config.json at HF revision
// 4f9088ea66c21f2b99ed657d1941c306b03e84d2), config.json parser, feature tap mapping, KV sizing, and the
// host+device BF16 helpers that the CPU oracle and the gfx1151 kernels share.
//
// Upstream math source: sglang main python/sglang/srt/models/dflash.py (DFlash2DraftModel, CandidateSelector)
// plus the HF repo patch sglang_inkling_dflash2.py (selector_softcap_mode = "after_correction", valid vocab =
// text_config.vocab_size, capture ids end at the final-norm visit) and sglang main
// python/sglang/srt/models/inkling2.py (feature id v = residual partial BEFORE visit v; id == num_layer_visits
// = self.norm(state.compute_output()), the post-final-norm hidden state).
#pragma once

#include "../../exl3/safetensors.h"
#include "arena_plan.h"
#include "family.h"
#include "geometry.h"
#include "../../runtime/dflash_tree.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define INKLING_DFLASH_HD __host__ __device__
#else
#define INKLING_DFLASH_HD
#endif

namespace crucible::inkling2 {

inline constexpr int kDFlashMaxTaps = 8;
inline constexpr int kDFlashMaxBlock = dflash::kBlockRows;
inline constexpr int kDFlashMaxSlotBatch = 8;
inline constexpr int kDFlashMaxTopK = 32;
inline constexpr int kDFlashRtMaxBlock = 8;     // == kDFlashLinRows in gpu_dflash_kernels.h
inline constexpr int kDFlashRtTopKChunks = 32;  // == kDFlashTopKChunks

struct Inkling2DFlashGeometry {
  int hidden = 0;
  int layers = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int intermediate = 0;
  int vocab = 0;           // padded storage rows of the selector codebooks (201024)
  int unpadded_vocab = 0;  // valid candidate rows of the target head (200058)
  int block_size = 0;      // anchor + (block_size - 1) mask rows
  int conv_taps = 0;
  int conv_group_size = 0;
  int selector_rank = 0;
  int selector_top_k = 0;
  int mask_token_id = 0;
  int sliding_window = 0;  // HF semantics: the window includes the query token
  int num_taps = 0;
  std::array<int, kDFlashMaxTaps> target_layer_ids = {};  // sorted visit ids; last == target LogicalApps()
  float rms_norm_eps = 0.0f;
  float rope_theta = 0.0f;
  float final_logit_softcap = 0.0f;  // applied AFTER the selector correction (after_correction mode)
  int max_context = 0;

  constexpr int ConvGroups() const noexcept { return conv_group_size > 0 ? hidden / conv_group_size : 0; }
  constexpr int ConvProjOut() const noexcept { return 2 * conv_taps * ConvGroups(); }
  constexpr int QDim() const noexcept { return q_heads * head_dim; }
  constexpr int KvDim() const noexcept { return kv_heads * head_dim; }
  constexpr int GqaRatio() const noexcept { return kv_heads > 0 ? q_heads / kv_heads : 0; }
  constexpr int FeatureWidth() const noexcept { return num_taps * hidden; }
  constexpr int Proposals() const noexcept { return block_size - 1; }

  constexpr bool IsValid() const noexcept {
    if (hidden <= 0 || layers <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 || intermediate <= 0) return false;
    if (head_dim % 2 != 0 || q_heads % kv_heads != 0) return false;
    if (vocab <= 0 || unpadded_vocab <= 0 || unpadded_vocab > vocab) return false;
    if (block_size < 2 || block_size > kDFlashMaxBlock) return false;
    if (conv_taps < 1 || conv_taps > block_size) return false;
    if (conv_group_size <= 0 || hidden % conv_group_size != 0) return false;
    if (selector_rank <= 0 || selector_top_k <= 0 || selector_top_k > kDFlashMaxTopK) return false;
    if (selector_top_k > unpadded_vocab) return false;
    if (mask_token_id < 0 || mask_token_id >= unpadded_vocab) return false;
    if (sliding_window < block_size) return false;
    if (num_taps <= 0 || num_taps > kDFlashMaxTaps) return false;
    for (int i = 0; i < num_taps; ++i) {
      if (target_layer_ids[size_t(i)] < 0) return false;
      if (i > 0 && target_layer_ids[size_t(i)] <= target_layer_ids[size_t(i - 1)]) return false;
    }
    for (int i = num_taps; i < kDFlashMaxTaps; ++i) {
      if (target_layer_ids[size_t(i)] != 0) return false;
    }
    constexpr float kInf = std::numeric_limits<float>::infinity();
    if (!(rms_norm_eps > 0.0f && rms_norm_eps < kInf) || !(rope_theta > 0.0f && rope_theta < kInf) ||
        !(final_logit_softcap > 0.0f && final_logit_softcap < kInf)) {
      return false;
    }
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (int64_t(q_heads) * int64_t(head_dim) > kMaxInt) return false;
    if (int64_t(kv_heads) * int64_t(head_dim) > kMaxInt) return false;
    if (int64_t(num_taps) * int64_t(hidden) > kMaxInt) return false;
    if (int64_t(2) * int64_t(conv_taps) * int64_t(hidden / conv_group_size) > kMaxInt) return false;
    return max_context > 0 && sliding_window <= max_context;
  }
  constexpr bool operator==(const Inkling2DFlashGeometry&) const = default;
};

// Upstream incoai/Inkling-2-Mini-DFlash2 (config.json, HF revision 4f9088ea66c2).
inline constexpr Inkling2DFlashGeometry kInkling2MiniDFlash = {
    .hidden = 2304,
    .layers = 5,
    .q_heads = 32,
    .kv_heads = 8,
    .head_dim = 128,
    .intermediate = 6912,
    .vocab = 201024,
    .unpadded_vocab = 200058,
    .block_size = 8,
    .conv_taps = 2,
    .conv_group_size = 16,
    .selector_rank = 256,
    .selector_top_k = 16,
    .mask_token_id = 200056,
    .sliding_window = 2048,
    .num_taps = 4,
    .target_layer_ids = {5, 23, 41, 48, 0, 0, 0, 0},
    .rms_norm_eps = 1e-6f,
    .rope_theta = 10000.0f,
    .final_logit_softcap = 30.0f,
    .max_context = 1048576,
};

// Synthetic oracle geometry paired with kInkling2Tiny (16 logical visits).
inline constexpr Inkling2DFlashGeometry kInkling2TinyDFlash = {
    .hidden = 32,
    .layers = 2,
    .q_heads = 4,
    .kv_heads = 2,
    .head_dim = 8,
    .intermediate = 48,
    .vocab = 48,
    .unpadded_vocab = 40,
    .block_size = 4,
    .conv_taps = 2,
    .conv_group_size = 4,
    .selector_rank = 8,
    .selector_top_k = 4,
    .mask_token_id = 39,
    .sliding_window = 6,
    .num_taps = 4,
    .target_layer_ids = {2, 6, 10, 16, 0, 0, 0, 0},
    .rms_norm_eps = 1e-6f,
    .rope_theta = 10000.0f,
    .final_logit_softcap = 30.0f,
    .max_context = 64,
};

struct DFlashTapBuffer {
  const Inkling2DFlashGeometry* geom = nullptr;
  float* rows = nullptr;
  int capacity = 0;
};

// The draft has no embedding or head. It reuses embed_norm(embed_tokens(id)) and the target unembed, so the
// widths and vocab must match, and the final capture id must be the post-final-norm visit.
inline constexpr bool ValidateDFlashAgainstTarget(const Inkling2DFlashGeometry& d,
                                                  const Inkling2Geometry& t) noexcept {
  if (!d.IsValid() || !t.IsValid()) return false;
  if (d.hidden != t.hidden || d.vocab != t.vocab || d.unpadded_vocab != t.unpadded_vocab) return false;
  if (d.final_logit_softcap != t.final_logit_softcap) return false;
  if (d.target_layer_ids[size_t(d.num_taps - 1)] != t.LogicalApps()) return false;
  return d.max_context <= t.max_context;
}

// Tap slot for the residual partial AFTER logical visit app (feature id app + 1), or -1.
// The final tap (id == LogicalApps()) is never a visit output: it is the post-final-norm row.
inline constexpr int DFlashTapAfterApp(const Inkling2DFlashGeometry& d, const Inkling2Geometry& t, int app) noexcept {
  if (app < 0 || app + 1 >= t.LogicalApps()) return -1;
  for (int k = 0; k < d.num_taps; ++k) {
    if (d.target_layer_ids[size_t(k)] == app + 1) return k;
  }
  return -1;
}

// Tap slot for the embedding row (feature id 0), or -1.
inline constexpr int DFlashTapForEmbedding(const Inkling2DFlashGeometry& d) noexcept {
  return d.target_layer_ids[0] == 0 ? 0 : -1;
}

inline constexpr int DFlashFinalNormTap(const Inkling2DFlashGeometry& d) noexcept { return d.num_taps - 1; }

// Fixed BF16 sliding-window K+V ring bytes per stream across all draft layers (40 MiB for Inkling 2 Mini).
inline constexpr uint64_t DFlashRingKvBytes(const Inkling2DFlashGeometry& d) noexcept {
  if (!d.IsValid()) return 0;
  const auto sat_mul = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
    if (a == 0 || b == 0) return 0;
    if (a > std::numeric_limits<uint64_t>::max() / b) return std::numeric_limits<uint64_t>::max();
    return a * b;
  };
  const uint64_t per_tok = sat_mul(sat_mul(2ULL, uint64_t(d.KvDim())), 2ULL);
  return sat_mul(sat_mul(uint64_t(d.layers), uint64_t(d.sliding_window)), per_tok);
}

struct DFlashDeviceStatePlan {
  size_t kv_bytes = 0;
  size_t pending_bytes = 0;
  size_t total_bytes = 0;
};

inline DFlashDeviceStatePlan PlanDFlashDeviceStateBytes(const Inkling2DFlashGeometry& g, int pending_cap = 256) {
  if (!g.IsValid()) throw std::invalid_argument("inkling2 dflash: invalid geometry");
  if (pending_cap < 1) throw std::invalid_argument("inkling2 dflash: pending_cap must be positive");
  const size_t kv_bytes = CheckedMul4(size_t(g.layers), size_t(g.sliding_window), size_t(g.KvDim()), sizeof(uint16_t));
  const size_t pending_bytes = CheckedMul3(size_t(pending_cap), size_t(g.FeatureWidth()), sizeof(float));
  const size_t total = CheckedAddBytes(CheckedMulBytes(2, Align256(kv_bytes)), Align256(pending_bytes));
  return {kv_bytes, pending_bytes, total};
}

struct DFlashWorkspacePlan {
  int logits_stride_cap = 0;
  std::array<size_t, 24> f32_bytes{};
  std::array<size_t, 8> i32_bytes{};
  size_t total_bytes = 0;
};

inline DFlashWorkspacePlan PlanDFlashWorkspaceBytes(const Inkling2DFlashGeometry& g, int commit_rows = 256,
                                                    int batch = 1) {
  if (!g.IsValid()) throw std::invalid_argument("inkling2 dflash: invalid geometry");
  if (commit_rows < 1) throw std::invalid_argument("inkling2 dflash: commit_rows must be positive");
  if (batch < 1 || batch > kDFlashMaxSlotBatch) throw std::invalid_argument("inkling2 dflash: invalid batch size");
  DFlashWorkspacePlan plan;
  plan.logits_stride_cap = CheckedIntSize(CheckedAlignUp(size_t(g.vocab), 128));
  const size_t B = size_t(batch);
  const size_t Bk = CheckedMulBytes(size_t(g.block_size), B);
  const size_t P = CheckedMulBytes(size_t(g.Proposals()), B);
  const size_t D = size_t(g.hidden);
  const size_t K = size_t(g.selector_top_k);
  const size_t C = size_t(commit_rows);
  const size_t batch_commit = CheckedMulBytes(size_t(kDFlashRtMaxBlock), size_t(kDFlashMaxSlotBatch));
  const std::array<size_t, 24> f32 = {
      CheckedMulBytes(batch_commit, size_t(g.FeatureWidth())),
      CheckedMulBytes(C, D),
      CheckedMulBytes(C, D),
      CheckedMulBytes(C, size_t(g.KvDim())),
      CheckedMulBytes(C, size_t(g.KvDim())),
      CheckedMulBytes(Bk, D),
      CheckedMulBytes(Bk, D),
      CheckedMulBytes(Bk, D),
      CheckedMulBytes(Bk, D),
      CheckedMulBytes(Bk, size_t(g.ConvProjOut())),
      CheckedMulBytes(Bk, size_t(g.ConvProjOut())),
      CheckedMulBytes(Bk, size_t(g.QDim())),
      CheckedMulBytes(Bk, size_t(g.KvDim())),
      CheckedMulBytes(Bk, size_t(g.KvDim())),
      CheckedMulBytes(Bk, size_t(g.QDim())),
      CheckedMulBytes(Bk, size_t(g.intermediate)),
      CheckedMulBytes(Bk, size_t(g.intermediate)),
      CheckedMulBytes(P, D),
      CheckedMulBytes(P, size_t(plan.logits_stride_cap)),
      CheckedMul3(P, size_t(kDFlashRtTopKChunks), K),
      CheckedMulBytes(P, K),
      CheckedMulBytes(P, size_t(g.selector_rank)),
      CheckedMul3(P, K, K),
      CheckedMulBytes(P, K),
  };
  const std::array<size_t, 8> i32 = {
      Bk,
      CheckedMul3(P, size_t(kDFlashRtTopKChunks), K),
      CheckedMulBytes(P, K),
      P,
      P,
      batch_commit,
      batch_commit,
      batch_commit,
  };
  for (size_t idx = 0; idx < f32.size(); ++idx) {
    plan.f32_bytes[idx] = CheckedAddBytes(CheckedMulBytes(f32[idx], sizeof(float)), 16);
    plan.total_bytes = CheckedAddBytes(plan.total_bytes, Align256(plan.f32_bytes[idx]));
  }
  for (size_t idx = 0; idx < i32.size(); ++idx) {
    plan.i32_bytes[idx] = CheckedAddBytes(CheckedMulBytes(i32[idx], sizeof(int)), 16);
    plan.total_bytes = CheckedAddBytes(plan.total_bytes, Align256(plan.i32_bytes[idx]));
  }
  return plan;
}

// ---- Host + device numeric helpers ----------------------------------------------------------------

INKLING_DFLASH_HD inline uint32_t DFlashF32Bits(float x) {
#ifdef __HIP_DEVICE_COMPILE__
  return __float_as_uint(x);
#else
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

INKLING_DFLASH_HD inline float DFlashBitsF32(uint32_t u) {
#ifdef __HIP_DEVICE_COMPILE__
  return __uint_as_float(u);
#else
  float y;
  std::memcpy(&y, &u, sizeof(y));
  return y;
#endif
}

// BF16 round-to-nearest-even. NaN stays NaN (quiet bit set).
INKLING_DFLASH_HD inline uint16_t DFlashF32ToBf16(float x) {
  uint32_t u = DFlashF32Bits(x);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) return uint16_t((u >> 16) | 0x0040u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

INKLING_DFLASH_HD inline float DFlashBf16ToF32(uint16_t b) { return DFlashBitsF32(uint32_t(b) << 16); }

INKLING_DFLASH_HD inline float DFlashRoundBf16(float x) { return DFlashBf16ToF32(DFlashF32ToBf16(x)); }

INKLING_DFLASH_HD inline float DFlashSoftcap(float x, float cap) { return cap * tanhf(x / cap); }

// NeoX RoPE inverse frequency in FP32, as sglang get_rope: 1 / theta^(2i / head_dim).
inline float DFlashRopeInvFreq(float theta, int i, int head_dim) {
  return 1.0f / std::pow(theta, float(2 * i) / float(head_dim));
}

// ---- config.json parser ---------------------------------------------------------------------------

inline int DFlashJsonInt(st::Scanner& s, const char* field) {
  const double v = s.Real();
  if (!(v >= double(std::numeric_limits<int>::min()) && v <= double(std::numeric_limits<int>::max())) ||
      v != std::floor(v)) {
    throw std::runtime_error(std::string("inkling2 dflash: field ") + field + " is not a 32-bit integer");
  }
  return int(v);
}

inline bool DFlashJsonBool(st::Scanner& s) {
  const bool is_true = s.Peek('t');
  if (!is_true && !s.Peek('f')) throw std::runtime_error("inkling2 dflash: expected a JSON boolean");
  s.Skip();
  return is_true;
}

// Parses the draft config.json fail-closed. Unpadded vocab comes from the target (text_config.vocab_size).
inline Inkling2DFlashGeometry ParseDFlashConfigText(const std::string& text, const Inkling2Geometry& target,
                                                    const std::string& origin = "config.json") {
  Inkling2DFlashGeometry g;
  std::set<std::string> seen;
  bool arch_ok = false, causal_false = false, swa_on = false, act_silu = false, no_bias = false, untied = false;
  bool softcap_after = false, rope_default = false, layer_types_ok = false;
  int num_target_layers = -1;
  int n_layer_types = 0;

  auto parse_dflash = [&](st::Scanner& sc) {
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string key = sc.Str();
      sc.Expect(':');
      if (!seen.insert("dflash." + key).second) throw std::runtime_error("inkling2 dflash: duplicate " + key);
      if (key == "block_size") g.block_size = DFlashJsonInt(sc, "block_size");
      else if (key == "conv_group_size") g.conv_group_size = DFlashJsonInt(sc, "conv_group_size");
      else if (key == "conv_kernel_size") g.conv_taps = DFlashJsonInt(sc, "conv_kernel_size");
      else if (key == "final_logit_softcapping") g.final_logit_softcap = float(sc.Real());
      else if (key == "mask_token_id") g.mask_token_id = DFlashJsonInt(sc, "mask_token_id");
      else if (key == "selector_rank") g.selector_rank = DFlashJsonInt(sc, "selector_rank");
      else if (key == "selector_top_k") g.selector_top_k = DFlashJsonInt(sc, "selector_top_k");
      else if (key == "selector_softcap_mode") softcap_after = sc.Str() == "after_correction";
      else if (key == "target_layer_ids") {
        const auto arr = sc.IntArray();
        if (arr.empty() || arr.size() > size_t(kDFlashMaxTaps)) {
          throw std::runtime_error("inkling2 dflash: target_layer_ids count out of range");
        }
        g.num_taps = int(arr.size());
        for (size_t i = 0; i < arr.size(); ++i) {
          if (arr[i] < 0 || arr[i] > int64_t(std::numeric_limits<int>::max())) {
            throw std::runtime_error("inkling2 dflash: target_layer_ids entry out of range");
          }
          g.target_layer_ids[i] = int(arr[i]);
        }
      } else sc.Skip();
      sc.Separator('}');
    }
    sc.Expect('}');
  };
  auto parse_rope = [&](st::Scanner& sc) {
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string key = sc.Str();
      sc.Expect(':');
      if (!seen.insert("rope_parameters." + key).second) throw std::runtime_error("inkling2 dflash: duplicate " + key);
      if (key == "rope_theta") g.rope_theta = float(sc.Real());
      else if (key == "rope_type") rope_default = sc.Str() == "default";
      else throw std::runtime_error("inkling2 dflash: unsupported rope_parameters field " + key);
      sc.Separator('}');
    }
    sc.Expect('}');
  };

  st::Scanner s(text, origin, /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (!seen.insert(key).second) throw std::runtime_error("inkling2 dflash: duplicate field " + key);
    if (key == "architectures") {
      s.Expect('[');
      while (!s.Peek(']')) {
        if (s.Str() == "DFlash2DraftModel") arch_ok = true;
        s.Separator(']');
      }
      s.Expect(']');
    } else if (key == "dflash_config") parse_dflash(s);
    else if (key == "rope_parameters") parse_rope(s);
    else if (key == "layer_types") {
      layer_types_ok = true;
      s.Expect('[');
      while (!s.Peek(']')) {
        if (s.Str() != "sliding_attention") layer_types_ok = false;
        ++n_layer_types;
        s.Separator(']');
      }
      s.Expect(']');
    } else if (key == "hidden_size") g.hidden = DFlashJsonInt(s, "hidden_size");
    else if (key == "num_hidden_layers") g.layers = DFlashJsonInt(s, "num_hidden_layers");
    else if (key == "num_attention_heads") g.q_heads = DFlashJsonInt(s, "num_attention_heads");
    else if (key == "num_key_value_heads") g.kv_heads = DFlashJsonInt(s, "num_key_value_heads");
    else if (key == "head_dim") g.head_dim = DFlashJsonInt(s, "head_dim");
    else if (key == "intermediate_size") g.intermediate = DFlashJsonInt(s, "intermediate_size");
    else if (key == "vocab_size") g.vocab = DFlashJsonInt(s, "vocab_size");
    else if (key == "max_position_embeddings") g.max_context = DFlashJsonInt(s, "max_position_embeddings");
    else if (key == "rms_norm_eps") g.rms_norm_eps = float(s.Real());
    else if (key == "sliding_window") g.sliding_window = DFlashJsonInt(s, "sliding_window");
    else if (key == "num_target_layers") num_target_layers = DFlashJsonInt(s, "num_target_layers");
    else if (key == "is_causal") causal_false = !DFlashJsonBool(s);
    else if (key == "use_sliding_window") swa_on = DFlashJsonBool(s);
    else if (key == "attention_bias") no_bias = !DFlashJsonBool(s);
    else if (key == "tie_word_embeddings") untied = !DFlashJsonBool(s);
    else if (key == "hidden_act") act_silu = s.Str() == "silu";
    else s.Skip();
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();

  auto require = [&](bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("inkling2 dflash: unsupported config: ") + what);
  };
  require(arch_ok, "architectures must list DFlash2DraftModel");
  require(causal_false, "is_causal must be false (bidirectional block attention)");
  require(swa_on && layer_types_ok && n_layer_types == g.layers, "every layer must be sliding_attention");
  require(act_silu, "hidden_act must be silu");
  require(no_bias, "attention_bias must be false");
  require(untied, "tie_word_embeddings must be false");
  require(softcap_after, "dflash_config.selector_softcap_mode must be after_correction");
  require(rope_default, "rope_parameters.rope_type must be default");
  require(num_target_layers == target.LogicalApps(), "num_target_layers must equal the target visit count");
  g.unpadded_vocab = target.unpadded_vocab;
  require(g.IsValid(), "geometry failed validation");
  require(ValidateDFlashAgainstTarget(g, target), "geometry does not match the target");
  // The published Mini selector and feature adapter require this exact checkpoint layout.
  // Route overrides change target equality but not the Mini draft manifest or its ring allocation.
  if (target.hidden == kInkling2Mini.hidden && target.layers == kInkling2Mini.layers)
    require(g == kInkling2MiniDFlash, "unexpected Inkling 2 Mini draft layout");
  return g;
}

inline Inkling2DFlashGeometry ParseDFlashConfigJson(const std::string& path, const Inkling2Geometry& target) {
  return ParseDFlashConfigText(ReadConfigFileBounded(path), target, path);
}

}  // namespace crucible::inkling2
