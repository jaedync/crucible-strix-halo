// Fail-closed config.json parser and checkpoint family detector for glm5_next (Glm5NextForConditionalGeneration).
// Pure host C++20 with zero HIP dependency.
#pragma once

#include "../../exl3/safetensors.h"
#include "geometry.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace crucible::glm5next {

inline constexpr std::string_view kGlm5NextModelType = "glm5_next";
inline constexpr std::string_view kGlm5NextTextModelType = "glm5_next_text";
inline constexpr std::string_view kGlm5NextVisionModelType = "glm5_next_vision";
inline constexpr std::string_view kGlm5NextArchitecture = "Glm5NextForConditionalGeneration";

struct Glm5NextQuantConfig {
  std::string quant_method;  // "exl3" or empty for dense BF16/FP16
  double bits = 0.0;
  int head_bits = 0;
  int vision_bits = 0;
  int mtp_bits = 0;
  std::string out_scales;
  std::string codebook;  // "mul1" for EXL3
};

struct Glm5NextConfig {
  std::string model_type = "glm5_next";
  std::string text_model_type = "glm5_next_text";
  std::string vision_model_type = "glm5_next_vision";
  std::vector<std::string> architectures;
  Glm5NextGeometry geom = kGlm5NextFlash;
  bool has_vision = false;
  Glm5NextVisionGeometry vision = kGlm5NextVision;
  std::vector<LayerKind> layer_types;
  std::vector<MlpKind> mlp_layer_types;
  std::vector<int> eos_token_ids = {154820, 154827, 154829};
  Glm5NextQuantConfig quant;

  int NumKdaLayers() const noexcept {
    int c = 0;
    for (LayerKind k : layer_types) {
      if (k == LayerKind::kLinearKda) ++c;
    }
    return c;
  }

  int NumMlaLayers() const noexcept {
    int c = 0;
    for (LayerKind k : layer_types) {
      if (k == LayerKind::kMlaDsa) ++c;
    }
    return c;
  }

  int NumDenseMlpLayers() const noexcept {
    int c = 0;
    for (MlpKind k : mlp_layer_types) {
      if (k == MlpKind::kDense) ++c;
    }
    return c;
  }

  int NumSparseMoeLayers() const noexcept {
    int c = 0;
    for (MlpKind k : mlp_layer_types) {
      if (k == MlpKind::kSparseMoe) ++c;
    }
    return c;
  }

  int PrimaryEos() const noexcept {
    return eos_token_ids.empty() ? geom.pad_token_id : eos_token_ids.front();
  }
};

namespace detail {

// Owns one file descriptor, or none (-1).
struct ScopedFd {
  int fd = -1;
  explicit ScopedFd(int f) : fd(f) {}
  ~ScopedFd() {
    if (fd >= 0) ::close(fd);
  }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
};

// A Hugging Face snapshot links config.json to ../../blobs, so the open follows symlinks. O_NONBLOCK keeps a FIFO from
// blocking the open, and the limit bounds the parser input also when the file grows during the read.
inline std::string ReadConfigJsonBounded(const std::string& path) {
  constexpr size_t kMaxBytes = size_t(4) << 20;
  const auto fail = [&](const std::string& why) -> std::string {
    throw std::runtime_error("glm5_next config: " + why + " " + st::BaseName(path));
  };
  const ScopedFd file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
  if (file.fd < 0) return fail("cannot open (" + std::string(std::strerror(errno)) + ")");
  struct stat sb{};
  if (::fstat(file.fd, &sb) != 0 || !S_ISREG(sb.st_mode)) return fail("not a regular file:");
  std::string text;
  char buf[16384];
  for (;;) {
    const ssize_t got = ::read(file.fd, buf, sizeof(buf));
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) return fail("cannot read (" + std::string(std::strerror(errno)) + ")");
    if (got == 0) return text;
    if (static_cast<size_t>(got) > kMaxBytes - text.size()) return fail("more than 4 MiB in");
    text.append(buf, static_cast<size_t>(got));
  }
}

inline int ReadInt32(st::Scanner& s, const char* field) {
  const int64_t v = s.Int();
  if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max())) {
    throw std::runtime_error(std::string("glm5_next config: ") + field + " exceeds 32-bit integer range");
  }
  return static_cast<int>(v);
}

inline bool ReadBool(st::Scanner& s, const char* field) {
  s.Ws();
  if (s.Peek('t')) {
    s.Skip();
    return true;
  }
  if (s.Peek('f')) {
    s.Skip();
    return false;
  }
  throw std::runtime_error(std::string("glm5_next config: ") + field + " must be a boolean");
}

inline float ReadFloat(st::Scanner& s, const char* field) {
  const double v = s.Real();
  if (!std::isfinite(v) || std::fabs(v) > double(std::numeric_limits<float>::max())) {
    throw std::runtime_error(std::string("glm5_next config: ") + field + " must be a finite float32");
  }
  return static_cast<float>(v);
}

inline std::vector<std::string> ReadStringArray(st::Scanner& s) {
  std::vector<std::string> out;
  s.Expect('[');
  while (!s.Peek(']')) {
    out.push_back(s.Str());
    s.Separator(']');
  }
  s.Expect(']');
  return out;
}

inline std::vector<int> ReadInt32OrArray(st::Scanner& s, const char* field) {
  std::vector<int> out;
  if (s.Peek('[')) {
    s.Expect('[');
    while (!s.Peek(']')) {
      out.push_back(ReadInt32(s, field));
      s.Separator(']');
    }
    s.Expect(']');
  } else {
    out.push_back(ReadInt32(s, field));
  }
  return out;
}

inline void ParseLinearAttnConfig(st::Scanner& s, Glm5NextGeometry& g,
                                  std::vector<int>& kda_layers, bool& has_kda_layers,
                                  std::vector<int>& full_layers, bool& has_full_layers) {
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (key == "num_heads") {
      g.kda_num_heads = ReadInt32(s, "linear_attn_config.num_heads");
    } else if (key == "head_dim") {
      g.kda_head_dim = ReadInt32(s, "linear_attn_config.head_dim");
    } else if (key == "short_conv_kernel_size") {
      g.kda_short_conv_kernel = ReadInt32(s, "linear_attn_config.short_conv_kernel_size");
    } else if (key == "gate_lower_bound") {
      g.kda_gate_lower_bound = ReadFloat(s, "linear_attn_config.gate_lower_bound");
    } else if (key == "kda_layers") {
      has_kda_layers = true;
      kda_layers = ReadInt32OrArray(s, "linear_attn_config.kda_layers");
    } else if (key == "full_attn_layers") {
      has_full_layers = true;
      full_layers = ReadInt32OrArray(s, "linear_attn_config.full_attn_layers");
    } else {
      s.Skip();
    }
    s.Separator('}');
  }
  s.Expect('}');
}

inline void ParseVisionConfig(st::Scanner& s, Glm5NextConfig& cfg) {
  cfg.has_vision = true;
  Glm5NextVisionGeometry& v = cfg.vision;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (key == "model_type") {
      cfg.vision_model_type = s.Str();
    } else if (key == "depth") {
      v.depth = ReadInt32(s, "vision_config.depth");
    } else if (key == "hidden_size") {
      v.hidden_size = ReadInt32(s, "vision_config.hidden_size");
    } else if (key == "intermediate_size") {
      v.intermediate_size = ReadInt32(s, "vision_config.intermediate_size");
    } else if (key == "num_heads") {
      v.num_heads = ReadInt32(s, "vision_config.num_heads");
    } else if (key == "image_size") {
      v.image_size = ReadInt32(s, "vision_config.image_size");
    } else if (key == "in_channels") {
      v.in_channels = ReadInt32(s, "vision_config.in_channels");
    } else if (key == "patch_size") {
      v.patch_size = ReadInt32(s, "vision_config.patch_size");
    } else if (key == "temporal_patch_size") {
      v.temporal_patch_size = ReadInt32(s, "vision_config.temporal_patch_size");
    } else if (key == "spatial_merge_size") {
      v.spatial_merge_size = ReadInt32(s, "vision_config.spatial_merge_size");
    } else if (key == "out_hidden_size") {
      v.out_hidden_size = ReadInt32(s, "vision_config.out_hidden_size");
    } else if (key == "projection_intermediate_size") {
      v.projection_intermediate_size = ReadInt32(s, "vision_config.projection_intermediate_size");
    } else if (key == "swiglu_limit") {
      v.swiglu_limit = ReadFloat(s, "vision_config.swiglu_limit");
    } else if (key == "attention_bias") {
      v.attention_bias = ReadBool(s, "vision_config.attention_bias");
    } else if (key == "rms_norm_eps") {
      v.rms_norm_eps = ReadFloat(s, "vision_config.rms_norm_eps");
    } else if (key == "hidden_act") {
      const std::string act = s.Str();
      if (act != "silu") {
        throw std::runtime_error("glm5_next config: unsupported vision_config.hidden_act: " + act);
      }
    } else {
      s.Skip();
    }
    s.Separator('}');
  }
  s.Expect('}');
}

inline void ParseQuantConfig(st::Scanner& s, Glm5NextQuantConfig& q) {
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (key == "quant_method") {
      q.quant_method = s.Str();
    } else if (key == "bits") {
      q.bits = s.Real();
      if (!std::isfinite(q.bits) || q.bits <= 0.0 || q.bits > 16.0) {
        throw std::runtime_error("glm5_next config: quantization_config.bits out of range");
      }
    } else if (key == "head_bits") {
      q.head_bits = ReadInt32(s, "quantization_config.head_bits");
    } else if (key == "vision_bits") {
      q.vision_bits = ReadInt32(s, "quantization_config.vision_bits");
    } else if (key == "mtp_bits") {
      q.mtp_bits = ReadInt32(s, "quantization_config.mtp_bits");
    } else if (key == "out_scales") {
      q.out_scales = s.Str();
    } else if (key == "codebook") {
      q.codebook = s.Str();
    } else {
      s.Skip();
    }
    s.Separator('}');
  }
  s.Expect('}');
}

struct TextParseScratch {
  std::vector<std::string> raw_layer_types;
  bool has_layer_types = false;
  std::vector<std::string> raw_mlp_types;
  bool has_mlp_types = false;
  std::vector<std::string> raw_indexer_types;
  bool has_indexer_types = false;
  std::vector<int> kda_layers;
  bool has_kda_layers = false;
  std::vector<int> full_layers;
  bool has_full_layers = false;
  std::string scoring_func = "sigmoid";
  std::string topk_method = "noaux_tc";
  std::string hidden_act = "silu";
};

inline void ParseTextFields(st::Scanner& s, Glm5NextConfig& cfg, TextParseScratch& sc) {
  Glm5NextGeometry& g = cfg.geom;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (key == "model_type") {
      cfg.text_model_type = s.Str();
    } else if (key == "hidden_size") {
      g.hidden_size = ReadInt32(s, "hidden_size");
    } else if (key == "num_hidden_layers") {
      g.num_hidden_layers = ReadInt32(s, "num_hidden_layers");
    } else if (key == "first_k_dense_replace") {
      g.first_k_dense_replace = ReadInt32(s, "first_k_dense_replace");
    } else if (key == "intermediate_size") {
      g.intermediate_size = ReadInt32(s, "intermediate_size");
    } else if (key == "vocab_size") {
      g.vocab_size = ReadInt32(s, "vocab_size");
    } else if (key == "max_position_embeddings") {
      g.max_position_embeddings = ReadInt32(s, "max_position_embeddings");
    } else if (key == "rms_norm_eps") {
      g.rms_norm_eps = ReadFloat(s, "rms_norm_eps");
    } else if (key == "swiglu_limit") {
      g.swiglu_limit = ReadFloat(s, "swiglu_limit");
    } else if (key == "tie_word_embeddings") {
      g.tie_word_embeddings = ReadBool(s, "tie_word_embeddings");
    } else if (key == "pad_token_id") {
      g.pad_token_id = ReadInt32(s, "pad_token_id");
    } else if (key == "eos_token_id") {
      cfg.eos_token_ids = ReadInt32OrArray(s, "eos_token_id");
    } else if (key == "num_nextn_predict_layers") {
      g.num_nextn_predict_layers = ReadInt32(s, "num_nextn_predict_layers");
    } else if (key == "mhc") {
      g.mhc = ReadBool(s, "mhc");
    } else if (key == "hc_mult") {
      g.hc_mult = ReadInt32(s, "hc_mult");
    } else if (key == "hc_sinkhorn_iters") {
      g.hc_sinkhorn_iters = ReadInt32(s, "hc_sinkhorn_iters");
    } else if (key == "hc_eps") {
      g.hc_eps = ReadFloat(s, "hc_eps");
    } else if (key == "num_attention_heads") {
      g.num_attention_heads = ReadInt32(s, "num_attention_heads");
    } else if (key == "num_key_value_heads") {
      g.num_key_value_heads = ReadInt32(s, "num_key_value_heads");
    } else if (key == "q_lora_rank") {
      g.q_lora_rank = ReadInt32(s, "q_lora_rank");
    } else if (key == "kv_lora_rank") {
      g.kv_lora_rank = ReadInt32(s, "kv_lora_rank");
    } else if (key == "qk_head_dim") {
      g.qk_head_dim = ReadInt32(s, "qk_head_dim");
    } else if (key == "qk_nope_head_dim") {
      g.qk_nope_head_dim = ReadInt32(s, "qk_nope_head_dim");
    } else if (key == "qk_rope_head_dim") {
      g.qk_rope_head_dim = ReadInt32(s, "qk_rope_head_dim");
    } else if (key == "v_head_dim") {
      g.v_head_dim = ReadInt32(s, "v_head_dim");
    } else if (key == "mla_use_nope") {
      g.mla_use_nope = ReadBool(s, "mla_use_nope");
    } else if (key == "index_n_heads") {
      g.index_n_heads = ReadInt32(s, "index_n_heads");
    } else if (key == "index_head_dim") {
      g.index_head_dim = ReadInt32(s, "index_head_dim");
    } else if (key == "index_kpool") {
      g.index_kpool = ReadInt32(s, "index_kpool");
    } else if (key == "index_kpool_compress") {
      g.index_kpool_compress = ReadBool(s, "index_kpool_compress");
    } else if (key == "index_kpool_always_select_tail") {
      g.index_kpool_always_select_tail = ReadBool(s, "index_kpool_always_select_tail");
    } else if (key == "index_topk") {
      g.index_topk = ReadInt32(s, "index_topk");
    } else if (key == "indexer_rope_interleave") {
      g.indexer_rope_interleave = ReadBool(s, "indexer_rope_interleave");
    } else if (key == "index_share_for_mtp_iteration") {
      g.index_share_for_mtp_iteration = ReadBool(s, "index_share_for_mtp_iteration");
    } else if (key == "rope_theta") {
      g.indexer_rope_theta = ReadFloat(s, "rope_theta");
    } else if (key == "n_routed_experts") {
      g.n_routed_experts = ReadInt32(s, "n_routed_experts");
    } else if (key == "num_experts_per_tok") {
      g.num_experts_per_tok = ReadInt32(s, "num_experts_per_tok");
    } else if (key == "n_shared_experts") {
      g.n_shared_experts = ReadInt32(s, "n_shared_experts");
    } else if (key == "moe_intermediate_size") {
      g.moe_intermediate_size = ReadInt32(s, "moe_intermediate_size");
    } else if (key == "n_group") {
      g.n_group = ReadInt32(s, "n_group");
    } else if (key == "topk_group") {
      g.topk_group = ReadInt32(s, "topk_group");
    } else if (key == "norm_topk_prob") {
      g.norm_topk_prob = ReadBool(s, "norm_topk_prob");
    } else if (key == "routed_scaling_factor") {
      g.routed_scaling_factor = ReadFloat(s, "routed_scaling_factor");
    } else if (key == "scoring_func") {
      sc.scoring_func = s.Str();
    } else if (key == "topk_method") {
      sc.topk_method = s.Str();
    } else if (key == "hidden_act") {
      sc.hidden_act = s.Str();
    } else if (key == "layer_types") {
      sc.has_layer_types = true;
      sc.raw_layer_types = ReadStringArray(s);
    } else if (key == "mlp_layer_types") {
      sc.has_mlp_types = true;
      sc.raw_mlp_types = ReadStringArray(s);
    } else if (key == "indexer_types") {
      sc.has_indexer_types = true;
      sc.raw_indexer_types = ReadStringArray(s);
    } else if (key == "linear_attn_config") {
      if (!s.Peek('{')) {
        throw std::runtime_error("glm5_next config: linear_attn_config must be a JSON object");
      }
      ParseLinearAttnConfig(s, g, sc.kda_layers, sc.has_kda_layers, sc.full_layers, sc.has_full_layers);
    } else {
      s.Skip();
    }
    s.Separator('}');
  }
  s.Expect('}');
}

}  // namespace detail

// Parses and fail-closed validates a GLM-5.3-Flash (glm5_next / glm5_next_text) config.json payload.
inline Glm5NextConfig ParseGlm5NextConfigJson(std::string_view json_text, std::string_view source = "config.json") {
  Glm5NextConfig cfg;
  detail::TextParseScratch sc;
  bool saw_model_type = false;
  bool saw_text_config = false;

  st::Scanner s(json_text, std::string(source), /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (key == "model_type") {
      cfg.model_type = s.Str();
      saw_model_type = true;
    } else if (key == "architectures") {
      cfg.architectures = detail::ReadStringArray(s);
    } else if (key == "text_config") {
      if (s.Peek('{')) {
        saw_text_config = true;
        detail::ParseTextFields(s, cfg, sc);
      } else if (s.Peek('n')) {
        s.Skip();
      } else {
        throw std::runtime_error("glm5_next config: text_config must be an object or null");
      }
    } else if (key == "vision_config") {
      if (s.Peek('{')) {
        detail::ParseVisionConfig(s, cfg);
      } else if (s.Peek('n')) {
        s.Skip();
      } else {
        throw std::runtime_error("glm5_next config: vision_config must be an object or null");
      }
    } else if (key == "quantization_config") {
      if (s.Peek('{')) {
        detail::ParseQuantConfig(s, cfg.quant);
      } else if (s.Peek('n')) {
        s.Skip();
      } else {
        throw std::runtime_error("glm5_next config: quantization_config must be an object or null");
      }
    } else if (key == "image_token_id") {
      cfg.geom.image_token_id = detail::ReadInt32(s, "image_token_id");
    } else if (key == "video_token_id") {
      cfg.geom.video_token_id = detail::ReadInt32(s, "video_token_id");
    } else if (key == "image_start_token_id") {
      cfg.geom.image_start_token_id = detail::ReadInt32(s, "image_start_token_id");
    } else if (key == "image_end_token_id") {
      cfg.geom.image_end_token_id = detail::ReadInt32(s, "image_end_token_id");
    } else if (key == "video_start_token_id") {
      cfg.geom.video_start_token_id = detail::ReadInt32(s, "video_start_token_id");
    } else if (key == "video_end_token_id") {
      cfg.geom.video_end_token_id = detail::ReadInt32(s, "video_end_token_id");
    } else if (key == "tie_word_embeddings") {
      cfg.geom.tie_word_embeddings = detail::ReadBool(s, "tie_word_embeddings");
    } else if (key == "eos_token_id") {
      cfg.eos_token_ids = detail::ReadInt32OrArray(s, "eos_token_id");
    } else {
      s.Skip();
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();

  // Support flat glm5_next_text config objects when text_config is omitted.
  if (!saw_text_config && cfg.model_type == kGlm5NextTextModelType) {
    st::Scanner flat(json_text, std::string(source), /*recover=*/true);
    detail::ParseTextFields(flat, cfg, sc);
  }

  if (!saw_model_type || (cfg.model_type != kGlm5NextModelType && cfg.model_type != kGlm5NextTextModelType)) {
    throw std::runtime_error("glm5_next config: unsupported model_type \"" + cfg.model_type + "\"");
  }
  if (!cfg.text_model_type.empty() && cfg.text_model_type != kGlm5NextTextModelType &&
      cfg.text_model_type != kGlm5NextModelType) {
    throw std::runtime_error("glm5_next config: unsupported text_config.model_type \"" + cfg.text_model_type + "\"");
  }
  if (sc.hidden_act != "silu") {
    throw std::runtime_error("glm5_next config: unsupported hidden_act \"" + sc.hidden_act + "\"");
  }
  if (sc.scoring_func != "sigmoid") {
    throw std::runtime_error("glm5_next config: unsupported scoring_func \"" + sc.scoring_func + "\"");
  }
  if (sc.topk_method != "noaux_tc") {
    throw std::runtime_error("glm5_next config: unsupported topk_method \"" + sc.topk_method + "\"");
  }
  if (!cfg.geom.IsValid()) {
    throw std::runtime_error("glm5_next config: invalid text geometry");
  }
  if (cfg.eos_token_ids.empty()) {
    throw std::runtime_error("glm5_next config: eos_token_id must not be empty");
  }
  for (int id : cfg.eos_token_ids) {
    if (id < 0 || id >= cfg.geom.vocab_size) {
      throw std::runtime_error("glm5_next config: eos_token_id out of vocab range");
    }
  }

  // Validate layer_types and cross-check linear_attn_config.kda_layers / full_attn_layers.
  if (sc.has_layer_types) {
    if (int(sc.raw_layer_types.size()) != cfg.geom.num_hidden_layers) {
      throw std::runtime_error("glm5_next config: layer_types length must equal num_hidden_layers");
    }
    cfg.layer_types.reserve(sc.raw_layer_types.size());
    for (const std::string& lt : sc.raw_layer_types) {
      if (lt == "linear_attention") {
        cfg.layer_types.push_back(LayerKind::kLinearKda);
      } else if (lt == "deepseek_sparse_attention") {
        cfg.layer_types.push_back(LayerKind::kMlaDsa);
      } else {
        throw std::runtime_error("glm5_next config: unsupported layer_types entry \"" + lt + "\"");
      }
    }
  } else {
    cfg.layer_types = cfg.geom.DefaultLayerTypes();
  }

  if (sc.has_kda_layers || sc.has_full_layers) {
    std::set<int> kda_set;
    std::set<int> full_set;
    for (int idx : sc.kda_layers) {
      if (idx < 0 || idx >= cfg.geom.num_hidden_layers || !kda_set.insert(idx).second) {
        throw std::runtime_error("glm5_next config: invalid or duplicate kda_layers index");
      }
      if (cfg.layer_types[size_t(idx)] != LayerKind::kLinearKda) {
        throw std::runtime_error("glm5_next config: kda_layers disagrees with layer_types");
      }
    }
    for (int idx : sc.full_layers) {
      if (idx < 0 || idx >= cfg.geom.num_hidden_layers || !full_set.insert(idx).second) {
        throw std::runtime_error("glm5_next config: invalid or duplicate full_attn_layers index");
      }
      if (cfg.layer_types[size_t(idx)] != LayerKind::kMlaDsa) {
        throw std::runtime_error("glm5_next config: full_attn_layers disagrees with layer_types");
      }
    }
    if (sc.has_kda_layers && int(kda_set.size()) != cfg.NumKdaLayers()) {
      throw std::runtime_error("glm5_next config: kda_layers count disagrees with layer_types");
    }
    if (sc.has_full_layers && int(full_set.size()) != cfg.NumMlaLayers()) {
      throw std::runtime_error("glm5_next config: full_attn_layers count disagrees with layer_types");
    }
  }

  // Validate indexer_types when present (GLM-5.3-Flash uses "full" for every layer).
  if (sc.has_indexer_types) {
    if (int(sc.raw_indexer_types.size()) != cfg.geom.num_hidden_layers) {
      throw std::runtime_error("glm5_next config: indexer_types length must equal num_hidden_layers");
    }
    for (const std::string& it : sc.raw_indexer_types) {
      if (it != "full") {
        throw std::runtime_error("glm5_next config: unsupported indexer_types entry \"" + it + "\"");
      }
    }
  }

  // Validate mlp_layer_types and cross-check first_k_dense_replace.
  if (sc.has_mlp_types) {
    if (int(sc.raw_mlp_types.size()) != cfg.geom.num_hidden_layers) {
      throw std::runtime_error("glm5_next config: mlp_layer_types length must equal num_hidden_layers");
    }
    cfg.mlp_layer_types.reserve(sc.raw_mlp_types.size());
    for (int i = 0; i < int(sc.raw_mlp_types.size()); ++i) {
      const std::string& mt = sc.raw_mlp_types[size_t(i)];
      if (mt == "dense") {
        cfg.mlp_layer_types.push_back(MlpKind::kDense);
      } else if (mt == "sparse") {
        cfg.mlp_layer_types.push_back(MlpKind::kSparseMoe);
      } else {
        throw std::runtime_error("glm5_next config: unsupported mlp_layer_types entry \"" + mt + "\"");
      }
      const bool expect_dense = (i < cfg.geom.first_k_dense_replace);
      if (expect_dense != (cfg.mlp_layer_types.back() == MlpKind::kDense)) {
        throw std::runtime_error("glm5_next config: mlp_layer_types disagrees with first_k_dense_replace");
      }
    }
  } else {
    cfg.mlp_layer_types = cfg.geom.DefaultMlpTypes();
  }

  // Validate vision_config when present.
  if (cfg.has_vision) {
    if (!cfg.vision_model_type.empty() && cfg.vision_model_type != kGlm5NextVisionModelType) {
      throw std::runtime_error("glm5_next config: unsupported vision_config.model_type \"" +
                               cfg.vision_model_type + "\"");
    }
    if (!cfg.vision.IsValid()) {
      throw std::runtime_error("glm5_next config: invalid vision_config geometry");
    }
    if (cfg.vision.out_hidden_size != cfg.geom.hidden_size) {
      throw std::runtime_error("glm5_next config: vision_config.out_hidden_size must match text hidden_size");
    }
  }

  // Validate quantization_config when present.
  if (!cfg.quant.quant_method.empty()) {
    if (cfg.quant.quant_method == "exl3") {
      if (!cfg.quant.codebook.empty() && cfg.quant.codebook != "mul1") {
        throw std::runtime_error("glm5_next config: unsupported EXL3 codebook \"" + cfg.quant.codebook + "\"");
      }
      if (cfg.quant.head_bits < 0 || cfg.quant.head_bits > 8 ||
          cfg.quant.vision_bits < 0 || cfg.quant.vision_bits > 8 ||
          cfg.quant.mtp_bits < 0 || cfg.quant.mtp_bits > 8) {
        throw std::runtime_error("glm5_next config: quantization_config head/vision/mtp bits out of range");
      }
    } else if (cfg.quant.quant_method != "fp8") {
      throw std::runtime_error("glm5_next config: unsupported quant_method \"" + cfg.quant.quant_method + "\"");
    }
  }

  return cfg;
}

// Fast pre-HIP family check for a checkpoint directory (returns false on missing or malformed config.json).
inline bool IsGlm5NextCheckpoint(const std::string& dir) noexcept {
  try {
    const std::string text = detail::ReadConfigJsonBounded(dir + "/config.json");
    st::Scanner s(text, "config.json", /*recover=*/true);
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string key = s.Str();
      s.Expect(':');
      if (key == "model_type") {
        const std::string mt = s.Str();
        return mt == kGlm5NextModelType || mt == kGlm5NextTextModelType;
      }
      s.Skip();
      s.Separator('}');
    }
    return false;
  } catch (...) {
    return false;
  }
}

inline Glm5NextConfig LoadGlm5NextConfig(const std::string& dir) {
  return ParseGlm5NextConfigJson(detail::ReadConfigJsonBounded(dir + "/config.json"), "config.json");
}

}  // namespace crucible::glm5next
