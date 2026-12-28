// Leaf geometry, 1M UMA KV sizing, and config.json mtp_config parser for the Inkling 2 Mini DSpark MTP drafter.
// Verified against upstream thinkingmachines/Inkling-2-Mini config.json (sha fcd43a4241eb).
#pragma once

#include "../../exl3/safetensors.h"
#include "family.h"
#include "geometry.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <set>
#include <string>
#include <vector>

namespace crucible::inkling2 {

inline constexpr int kMtpMaxLayers = 8;
inline constexpr int kMtpMaxTaps = 8;
inline constexpr int kMtpMaxBlockSize = 64;

inline constexpr uint64_t SaturatingMulU64(uint64_t a, uint64_t b) noexcept {
  if (a == 0 || b == 0) return 0;
  if (a > std::numeric_limits<uint64_t>::max() / b) return std::numeric_limits<uint64_t>::max();
  return a * b;
}

inline constexpr uint64_t SaturatingAddU64(uint64_t a, uint64_t b) noexcept {
  if (a > std::numeric_limits<uint64_t>::max() - b) return std::numeric_limits<uint64_t>::max();
  return a + b;
}

inline int ReadJsonInt32(st::Scanner& s, const char* field) {
  const int64_t v = s.Int();
  if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max())) {
    throw std::runtime_error(std::string("inkling2 mtp: ") + field + " exceeds 32-bit integer range");
  }
  return static_cast<int>(v);
}

struct Inkling2MtpGeometry {
  int hidden = 0;
  int layers = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int intermediate = 0;
  int vocab = 0;
  int unpadded_vocab = 0;
  int max_context = 0;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1000000.0f;
  int sliding_window = 0;
  int block_size = 0;
  int markov_rank = 0;
  int num_taps = 0;
  int num_local_layers = 0;
  std::array<int, kMtpMaxLayers> local_layer_ids = {};
  std::array<int, kMtpMaxTaps> target_layer_ids = {};  // 1-based logical visit indices into target trunk

  constexpr bool operator==(const Inkling2MtpGeometry&) const = default;

  constexpr bool IsLocalLayer(int layer) const noexcept {
    for (int i = 0; i < num_local_layers; ++i) {
      if (local_layer_ids[size_t(i)] == layer) return true;
    }
    return false;
  }

  constexpr int SlidingLayers() const noexcept { return num_local_layers; }
  constexpr int FullLayers() const noexcept { return layers - num_local_layers; }
  constexpr int RnnProjInDim() const noexcept { return 2 * markov_rank + 2 * hidden; }
  constexpr int RnnProjOutDim() const noexcept { return 3 * markov_rank; }

  constexpr bool IsValid() const noexcept {
    if (hidden <= 0 || layers <= 0 || layers > kMtpMaxLayers) return false;
    if (q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0) return false;
    if (head_dim <= 0 || (head_dim % 2) != 0) return false;  // NeoX RoPE requires even head_dim.
    if (intermediate <= 0 || vocab <= 0 || unpadded_vocab <= 0 || unpadded_vocab > vocab) return false;
    if (max_context <= 0 || sliding_window <= 0) return false;
    if (block_size < 2 || block_size > kMtpMaxBlockSize || markov_rank <= 0) return false;
    if (num_taps <= 0 || num_taps > kMtpMaxTaps) return false;
    if (num_local_layers < 0 || num_local_layers > layers || num_local_layers > kMtpMaxLayers) return false;
    if (!Inkling2Geometry::IsFinite(rms_norm_eps) || !(rms_norm_eps >= 0.0f)) return false;
    if (!Inkling2Geometry::IsFinite(rope_theta) || !(rope_theta > 0.0f)) return false;
    for (int i = 0; i < num_local_layers; ++i) {
      const int id = local_layer_ids[size_t(i)];
      if (id < 0 || id >= layers) return false;
      for (int j = 0; j < i; ++j) {
        if (local_layer_ids[size_t(j)] == id) return false;
      }
    }
    for (int i = num_local_layers; i < kMtpMaxLayers; ++i) {
      if (local_layer_ids[size_t(i)] != 0) return false;
    }
    for (int i = 0; i < num_taps; ++i) {
      const int id = target_layer_ids[size_t(i)];
      if (id < 1) return false;
      if (i > 0 && id <= target_layer_ids[size_t(i - 1)]) return false;
    }
    for (int i = num_taps; i < kMtpMaxTaps; ++i) {
      if (target_layer_ids[size_t(i)] != 0) return false;
    }
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (int64_t(q_heads) * int64_t(head_dim) > kMaxInt) return false;
    if (int64_t(kv_heads) * int64_t(head_dim) > kMaxInt) return false;
    if (2 * int64_t(markov_rank) + 2 * int64_t(hidden) > kMaxInt) return false;
    if (3 * int64_t(markov_rank) > kMaxInt) return false;
    return true;
  }
};

// Upstream thinkingmachines/Inkling-2-Mini DSpark MTP drafter (mtp.safetensors, 54 tensors).
inline constexpr Inkling2MtpGeometry kInkling2MiniMtp = {
    .hidden = 2304,
    .layers = 3,
    .q_heads = 24,
    .kv_heads = 8,
    .head_dim = 128,
    .intermediate = 9216,
    .vocab = 201024,
    .unpadded_vocab = 200058,
    .max_context = 1048576,
    .rms_norm_eps = 1e-6f,
    .rope_theta = 1000000.0f,
    .sliding_window = 1024,
    .block_size = 8,
    .markov_rank = 256,
    .num_taps = 4,
    .num_local_layers = 2,
    .local_layer_ids = {0, 2, 0, 0, 0, 0, 0, 0},
    .target_layer_ids = {5, 23, 41, 48, 0, 0, 0, 0},
};

// Synthetic oracle MTP geometry paired with kInkling2Tiny (all projections aligned to 16 for EXL3 tests).
inline constexpr Inkling2MtpGeometry kInkling2TinyMtp = {
    .hidden = 32,
    .layers = 3,
    .q_heads = 4,
    .kv_heads = 2,
    .head_dim = 8,
    .intermediate = 64,
    .vocab = 48,
    .unpadded_vocab = 40,
    .max_context = 64,
    .rms_norm_eps = 1e-6f,
    .rope_theta = 1000000.0f,
    .sliding_window = 6,
    .block_size = 4,
    .markov_rank = 16,
    .num_taps = 4,
    .num_local_layers = 2,
    .local_layer_ids = {0, 2, 0, 0, 0, 0, 0, 0},
    .target_layer_ids = {2, 6, 10, 16, 0, 0, 0, 0},
};

// Fixed BF16 sliding-window KV bytes across all local MTP layers (8 MiB for Inkling 2 Mini).
inline constexpr uint64_t MtpFixedSwaKvBytes(const Inkling2MtpGeometry& g) noexcept {
  if (!g.IsValid()) return 0;
  const uint64_t per_tok = SaturatingMulU64(
      SaturatingMulU64(2ULL, SaturatingMulU64(uint64_t(g.kv_heads), uint64_t(g.head_dim))), 2ULL);
  return SaturatingMulU64(SaturatingMulU64(uint64_t(g.SlidingLayers()), uint64_t(g.sliding_window)), per_tok);
}

// Per-token BF16 full-attention KV bytes across all non-local MTP layers (4 KiB/tok for Inkling 2 Mini).
inline constexpr uint64_t MtpTokenFullKvBytes(const Inkling2MtpGeometry& g) noexcept {
  if (!g.IsValid()) return 0;
  const uint64_t per_tok = SaturatingMulU64(
      SaturatingMulU64(2ULL, SaturatingMulU64(uint64_t(g.kv_heads), uint64_t(g.head_dim))), 2ULL);
  return SaturatingMulU64(uint64_t(g.FullLayers()), per_tok);
}

// Total BF16 MTP KV bytes per stream at context `ctx` (clamps SWA ring to min(ctx, sliding_window)).
inline constexpr uint64_t MtpTotalStreamBytes(const Inkling2MtpGeometry& g, int ctx) noexcept {
  if (!g.IsValid() || ctx <= 0) return 0;
  const uint64_t swa_cap = uint64_t(std::min(ctx, g.sliding_window));
  const uint64_t per_tok = SaturatingMulU64(
      SaturatingMulU64(2ULL, SaturatingMulU64(uint64_t(g.kv_heads), uint64_t(g.head_dim))), 2ULL);
  const uint64_t swa_bytes = SaturatingMulU64(SaturatingMulU64(uint64_t(g.SlidingLayers()), swa_cap), per_tok);
  const uint64_t full_bytes = SaturatingMulU64(MtpTokenFullKvBytes(g), uint64_t(ctx));
  return SaturatingAddU64(swa_bytes, full_bytes);
}

// Checks that MTP dimensions and 1-based target tap indices match the parent inkling2_loop target geometry.
inline constexpr bool ValidateMtpAgainstTarget(const Inkling2MtpGeometry& mtp,
                                               const Inkling2Geometry& target) noexcept {
  if (!mtp.IsValid() || !target.IsValid()) return false;
  if (mtp.hidden != target.hidden || mtp.vocab != target.vocab || mtp.unpadded_vocab != target.unpadded_vocab) {
    return false;
  }
  if (mtp.max_context > target.max_context) return false;
  const int logical_apps = target.LogicalApps();
  for (int i = 0; i < mtp.num_taps; ++i) {
    const int tap = mtp.target_layer_ids[size_t(i)];
    if (tap < 1 || tap > logical_apps) return false;
  }
  return true;
}

// Parses `mtp_config` (plus parent `text_config` vocab sizes) from config.json. Fails closed on any missing
// or unsupported field (including any markov_head_type other than "rnn_hidden").
inline Inkling2MtpGeometry ParseMtpConfigJson(const std::string& config_path) {
  const std::string text = ReadConfigFileBounded(config_path);

  Inkling2MtpGeometry g;
  bool saw_mtp = false;
  bool saw_markov_type = false;
  std::string markov_head_type;
  bool has_top_vocab = false;
  bool has_top_unpadded = false;
  bool has_text_vocab = false;
  bool has_text_unpadded = false;
  bool has_mtp_vocab = false;
  bool has_mtp_unpadded = false;
  int top_vocab = 0;
  int top_unpadded = 0;
  int text_vocab = 0;
  int text_unpadded = 0;
  int mtp_vocab = 0;
  int mtp_unpadded = 0;

  auto parse_vocab_obj = [&](st::Scanner& s) {
    std::set<std::string> text_fields;
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string key = s.Str();
      s.Expect(':');
      if (!text_fields.insert(key).second) {
        throw std::runtime_error("inkling2 mtp: duplicate text_config field " + key);
      }
      if (key == "vocab_size") {
        has_text_vocab = true;
        text_vocab = ReadJsonInt32(s, "vocab_size");
      } else if (key == "unpadded_vocab_size") {
        has_text_unpadded = true;
        text_unpadded = ReadJsonInt32(s, "unpadded_vocab_size");
      } else {
        s.Skip();
      }
      s.Separator('}');
    }
    s.Expect('}');
  };

  auto parse_mtp_obj = [&](st::Scanner& s) {
    if (saw_mtp) throw std::runtime_error("inkling2 mtp: duplicate mtp_config");
    saw_mtp = true;
    std::set<std::string> fields;
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string key = s.Str();
      s.Expect(':');
      if (!fields.insert(key).second) throw std::runtime_error("inkling2 mtp: duplicate field " + key);
      if (key == "hidden_size") {
        g.hidden = ReadJsonInt32(s, "hidden_size");
      } else if (key == "num_hidden_layers") {
        g.layers = ReadJsonInt32(s, "num_hidden_layers");
      } else if (key == "num_attention_heads") {
        g.q_heads = ReadJsonInt32(s, "num_attention_heads");
      } else if (key == "num_key_value_heads") {
        g.kv_heads = ReadJsonInt32(s, "num_key_value_heads");
      } else if (key == "head_dim") {
        g.head_dim = ReadJsonInt32(s, "head_dim");
      } else if (key == "intermediate_size") {
        g.intermediate = ReadJsonInt32(s, "intermediate_size");
      } else if (key == "vocab_size") {
        has_mtp_vocab = true;
        mtp_vocab = ReadJsonInt32(s, "vocab_size");
      } else if (key == "unpadded_vocab_size") {
        has_mtp_unpadded = true;
        mtp_unpadded = ReadJsonInt32(s, "unpadded_vocab_size");
      } else if (key == "max_position_embeddings") {
        g.max_context = ReadJsonInt32(s, "max_position_embeddings");
      } else if (key == "rms_norm_eps") {
        g.rms_norm_eps = float(s.Real());
      } else if (key == "rope_theta") {
        g.rope_theta = float(s.Real());
      } else if (key == "sliding_window_size") {
        g.sliding_window = ReadJsonInt32(s, "sliding_window_size");
      } else if (key == "block_size") {
        g.block_size = ReadJsonInt32(s, "block_size");
      } else if (key == "markov_rank") {
        g.markov_rank = ReadJsonInt32(s, "markov_rank");
      } else if (key == "markov_head_type") {
        saw_markov_type = true;
        markov_head_type = s.Str();
      } else if (key == "local_layer_ids") {
        const auto arr = s.IntArray();
        if (arr.size() > size_t(kMtpMaxLayers)) {
          throw std::runtime_error("inkling2 mtp: local_layer_ids exceeds max layers");
        }
        g.local_layer_ids.fill(0);
        g.num_local_layers = int(arr.size());
        for (size_t i = 0; i < arr.size(); ++i) {
          if (arr[i] < int64_t(std::numeric_limits<int>::min()) ||
              arr[i] > int64_t(std::numeric_limits<int>::max())) {
            throw std::runtime_error("inkling2 mtp: local_layer_ids entry exceeds 32-bit integer range");
          }
          g.local_layer_ids[i] = static_cast<int>(arr[i]);
        }
        std::sort(g.local_layer_ids.begin(), g.local_layer_ids.begin() + g.num_local_layers);
      } else if (key == "target_layer_ids") {
        const auto arr = s.IntArray();
        if (arr.empty() || arr.size() > size_t(kMtpMaxTaps)) {
          throw std::runtime_error("inkling2 mtp: target_layer_ids count out of range");
        }
        g.target_layer_ids.fill(0);
        g.num_taps = int(arr.size());
        for (size_t i = 0; i < arr.size(); ++i) {
          if (arr[i] < int64_t(std::numeric_limits<int>::min()) ||
              arr[i] > int64_t(std::numeric_limits<int>::max())) {
            throw std::runtime_error("inkling2 mtp: target_layer_ids entry exceeds 32-bit integer range");
          }
          g.target_layer_ids[i] = static_cast<int>(arr[i]);
        }
      } else {
        s.Skip();
      }
      s.Separator('}');
    }
    s.Expect('}');
  };

  std::set<std::string> top_fields;
  st::Scanner s(text, config_path, /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (!top_fields.insert(key).second) {
      throw std::runtime_error("inkling2 mtp: duplicate top-level field " + key);
    }
    if (key == "text_config") {
      if (!s.Peek('{')) throw std::runtime_error("inkling2 mtp: text_config must be a JSON object");
      parse_vocab_obj(s);
    } else if (key == "mtp_config") {
      if (!s.Peek('{')) throw std::runtime_error("inkling2 mtp: mtp_config must be a JSON object");
      parse_mtp_obj(s);
    } else if (key == "vocab_size") {
      has_top_vocab = true;
      top_vocab = ReadJsonInt32(s, "vocab_size");
    } else if (key == "unpadded_vocab_size") {
      has_top_unpadded = true;
      top_unpadded = ReadJsonInt32(s, "unpadded_vocab_size");
    } else {
      s.Skip();
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();

  if (!saw_mtp) throw std::runtime_error("inkling2 mtp: config.json missing mtp_config");
  if (!saw_markov_type || markov_head_type != "rnn_hidden") {
    throw std::runtime_error("inkling2 mtp: unsupported markov_head_type \"" + markov_head_type +
                             "\" (expected \"rnn_hidden\")");
  }
  if (has_mtp_vocab) {
    g.vocab = mtp_vocab;
  } else if (has_text_vocab) {
    g.vocab = text_vocab;
  } else if (has_top_vocab) {
    g.vocab = top_vocab;
  }
  if (has_mtp_unpadded) {
    g.unpadded_vocab = mtp_unpadded;
  } else if (has_text_unpadded) {
    g.unpadded_vocab = text_unpadded;
  } else if (has_top_unpadded) {
    g.unpadded_vocab = top_unpadded;
  } else {
    g.unpadded_vocab = g.vocab;
  }
  if (!g.IsValid()) {
    throw std::runtime_error("inkling2 mtp: parsed mtp_config failed geometry validation");
  }
  return g;
}

}  // namespace crucible::inkling2
