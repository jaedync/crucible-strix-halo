// Fail-closed config.json parser and checkpoint family detector for deepseek_v41 (DeepseekV41ForCausalLM).
// Pure host C++20 with zero HIP dependency.
#pragma once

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

#include "../../exl3/safetensors.h"
#include "geometry.h"

namespace crucible::deepseekv41 {

inline constexpr std::string_view kDeepseekV41ModelType = "deepseek_v41";
inline constexpr std::string_view kDeepseekV41TextModelType = "deepseek_v41_text";
inline constexpr std::string_view kDeepseekV41VisionModelType = "deepseek_v41_vision";
inline constexpr std::string_view kDeepseekV41Architecture = "DeepseekV41ForCausalLM";

struct DeepseekV41QuantConfig {
  std::string quant_method;  // "exl3", "fp8", or empty for dense BF16/FP32
  double bits = 0.0;
  int head_bits = 0;
  int vision_bits = 0;
  double mtp_bits = 0.0;
  std::string out_scales;
  std::string codebook;  // "mul1" for EXL3
};

struct DeepseekV41Config {
  std::string model_type = "deepseek_v41";
  std::string text_model_type = "deepseek_v41_text";
  std::string vision_model_type = "deepseek_v41_vision";
  std::vector<std::string> architectures;
  DeepseekV41Geometry geom = kDeepseekV41Flash;
  bool has_vision = false;
  DeepseekV41VisionGeometry vision = kDeepseekV41Vision;
  std::string scoring_func = "sqrtsoftplus";
  std::string topk_method = "noaux_tc";
  std::vector<int> compress_ratios =
      std::vector<int>(kDeepseekV41FlashCompressRatios.begin(), kDeepseekV41FlashCompressRatios.end());
  std::vector<int> kv_source_layer_ids =
      std::vector<int>(kDeepseekV41FlashKvSourceLayers.begin(), kDeepseekV41FlashKvSourceLayers.end());
  std::vector<int> index_source_layer_ids =
      std::vector<int>(kDeepseekV41FlashIndexSourceLayers.begin(), kDeepseekV41FlashIndexSourceLayers.end());
  std::vector<int> engram_layer_ids =
      std::vector<int>(kDeepseekV41FlashEngramLayers.begin(), kDeepseekV41FlashEngramLayers.end());
  std::vector<int64_t> engram_num_embeddings =
      std::vector<int64_t>(kDeepseekV41FlashEngramRows.begin(), kDeepseekV41FlashEngramRows.end());
  std::vector<int> dspark_target_layer_ids =
      std::vector<int>(kDeepseekV41FlashDsparkTargets.begin(), kDeepseekV41FlashDsparkTargets.end());
  std::vector<int> eos_token_ids = {1};
  DeepseekV41QuantConfig quant;

  bool IsKvSource(int layer_id) const noexcept {
    return std::find(kv_source_layer_ids.begin(), kv_source_layer_ids.end(), layer_id) != kv_source_layer_ids.end();
  }

  bool IsIndexSource(int layer_id) const noexcept {
    return std::find(index_source_layer_ids.begin(), index_source_layer_ids.end(), layer_id) !=
           index_source_layer_ids.end();
  }

  int EngramSlotIndex(int layer_id) const noexcept {
    for (size_t i = 0; i < engram_layer_ids.size(); ++i) {
      if (engram_layer_ids[i] == layer_id) return static_cast<int>(i);
    }
    return -1;
  }

  int KvSourceSlotIndex(int layer_id) const noexcept {
    for (size_t i = 0; i < kv_source_layer_ids.size(); ++i) {
      if (kv_source_layer_ids[i] == layer_id) return static_cast<int>(i);
    }
    return -1;
  }

  int CompressRatio(int layer_id) const noexcept {
    if (layer_id < 0 || static_cast<size_t>(layer_id) >= compress_ratios.size()) return 0;
    return compress_ratios[static_cast<size_t>(layer_id)];
  }

  // Returns the latest kv_source_layer_id <= layer_id, or -1 if none.
  int ActiveKvSourceFor(int layer_id) const noexcept {
    int src = -1;
    for (int id : kv_source_layer_ids) {
      if (id <= layer_id) src = id;
    }
    return src;
  }

  int PrimaryEos() const noexcept {
    return eos_token_ids.empty() ? geom.eos_token_id : eos_token_ids.front();
  }
};

// A prompt boundary, not a chunk boundary, determines which local KV rows exist.
// Absolute positions still address the encoder, compressed keys and ring writes.
struct Dsv41PrefillPlan {
  static constexpr int kDecoder = 20;
  static constexpr int kWindow = kDeepseekV41Flash.sliding_window;
  static constexpr int kTail = kWindow + 12;
  int begin = 0;
  int last_route_limit = std::numeric_limits<int>::max();

  // Apply the limit to the decoder rows left after Skip(), not to the original chunk.
  int RoutedRows(int layer, int rows) const noexcept {
    return layer == kDeepseekV41Flash.num_hidden_layers - 1 ? std::min(rows, last_route_limit) : rows;
  }
  int Skip(int pos, int rows) const noexcept { return std::clamp(begin - pos, 0, rows); }
  int History(int pos) const noexcept { return std::max(0, pos - begin); }
  bool HasWindow(int pos) const noexcept { return History(pos) >= std::min(pos, kWindow); }

  // A single-row gather addresses the ring directly, not a chronological copy.
  int WindowPosition(int pos, int rows) const noexcept {
    return rows == 1 && History(pos) >= kWindow ? pos : History(pos);
  }

  // A completed prefix can seed a different prompt only before the new tail.
  // A partial tail is private to the current prompt, even at a chunk boundary.
  bool CanAppend(int pos, int pending_begin) const noexcept {
    if (pending_begin) return begin == pending_begin;
    return !begin || pos <= begin;
  }
};

inline Dsv41PrefillPlan PlanDsv41Prefill(const DeepseekV41Config& cfg, int total, bool exact, bool full_logits,
                                         bool compute_logits = true) {
  using Plan = Dsv41PrefillPlan;
  if (exact || full_logits || cfg.geom.num_hidden_layers != kDeepseekV41Flash.num_hidden_layers) return {};
  Plan plan;
  plan.last_route_limit = compute_logits ? 1 : 0;
  if (total <= Plan::kTail || cfg.geom.sliding_window != Plan::kWindow ||
      cfg.geom.candidate_source_layer_id != Plan::kDecoder || cfg.kv_source_layer_ids.empty() ||
      cfg.kv_source_layer_ids.back() != Plan::kDecoder || !cfg.IsIndexSource(Plan::kDecoder) ||
      cfg.CompressRatio(Plan::kDecoder) != 1) return plan;
  // An injection or a tap outside the supported split needs the full stack.
  for (int layer : cfg.engram_layer_ids) if (layer >= Plan::kDecoder) return plan;
  for (int layer : cfg.dspark_target_layer_ids) if (layer <= Plan::kDecoder) return plan;
  plan.begin = total - Plan::kTail;
  return plan;
}

// Continues from an already-complete decoder sliding window when the new suffix is shorter than kTail.
// Keeps last_route_limit for layer 39 so non-logit rows skip routed MoE without dropping the local window.
inline Dsv41PrefillPlan ResolveDsv41PrefillPlan(const DeepseekV41Config& cfg, int total, bool exact, bool full_logits,
                                                bool compute_logits, int start_pos, int pending_decoder_begin,
                                                bool decoder_window_valid) {
  Dsv41PrefillPlan plan = PlanDsv41Prefill(cfg, total, exact, full_logits, compute_logits);
  if (plan.begin > 0 && pending_decoder_begin == 0 && start_pos > plan.begin && decoder_window_valid) {
    plan.begin = 0;
  }
  return plan;
}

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
    throw std::runtime_error("deepseek_v41 config: " + why + " " + st::BaseName(path));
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
    throw std::runtime_error(std::string("deepseek_v41 config: ") + field + " exceeds 32-bit integer range");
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
  throw std::runtime_error(std::string("deepseek_v41 config: ") + field + " must be a boolean");
}

inline float ReadFloat(st::Scanner& s, const char* field) {
  const double v = s.Real();
  if (!std::isfinite(v) || std::fabs(v) > double(std::numeric_limits<float>::max())) {
    throw std::runtime_error(std::string("deepseek_v41 config: ") + field + " must be a finite float32");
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

inline std::vector<int> ReadInt32Array(st::Scanner& s, const char* field) {
  std::vector<int> out;
  s.Expect('[');
  while (!s.Peek(']')) {
    out.push_back(ReadInt32(s, field));
    s.Separator(']');
  }
  s.Expect(']');
  return out;
}

inline std::vector<int> ReadInt32OrArray(st::Scanner& s, const char* field) {
  if (s.Peek('[')) return ReadInt32Array(s, field);
  return {ReadInt32(s, field)};
}

inline std::vector<int64_t> ReadInt64Array(st::Scanner& s) {
  std::vector<int64_t> out;
  s.Expect('[');
  while (!s.Peek(']')) {
    out.push_back(s.Int());
    s.Separator(']');
  }
  s.Expect(']');
  return out;
}

inline void ParseRopeScaling(st::Scanner& s, DeepseekV41Geometry& g) {
  s.Ws();
  if (s.Peek('n')) {
    s.Skip();
    return;
  }
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (key == "factor") {
      g.rope_factor = ReadFloat(s, "rope_scaling.factor");
    } else if (key == "beta_fast") {
      g.beta_fast = ReadFloat(s, "rope_scaling.beta_fast");
    } else if (key == "beta_slow") {
      g.beta_slow = ReadFloat(s, "rope_scaling.beta_slow");
    } else if (key == "original_max_position_embeddings") {
      g.original_max_position_embeddings = ReadInt32(s, "rope_scaling.original_max_position_embeddings");
    } else {
      s.Skip();
    }
    s.Separator('}');
  }
  s.Expect('}');
}

inline void ParseTextFields(st::Scanner& s, DeepseekV41Config& cfg) {
  DeepseekV41Geometry& g = cfg.geom;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (key == "model_type") {
      cfg.text_model_type = s.Str();
    } else if (key == "vocab_size") {
      g.vocab_size = ReadInt32(s, "vocab_size");
    } else if (key == "hidden_size") {
      g.hidden_size = ReadInt32(s, "hidden_size");
    } else if (key == "moe_intermediate_size") {
      g.moe_intermediate_size = ReadInt32(s, "moe_intermediate_size");
    } else if (key == "num_hidden_layers") {
      g.num_hidden_layers = ReadInt32(s, "num_hidden_layers");
    } else if (key == "num_attention_heads") {
      g.num_attention_heads = ReadInt32(s, "num_attention_heads");
    } else if (key == "num_key_value_heads") {
      g.num_key_value_heads = ReadInt32(s, "num_key_value_heads");
    } else if (key == "head_dim") {
      g.head_dim = ReadInt32(s, "head_dim");
    } else if (key == "qk_rope_head_dim") {
      g.qk_rope_head_dim = ReadInt32(s, "qk_rope_head_dim");
    } else if (key == "q_lora_rank") {
      g.q_lora_rank = ReadInt32(s, "q_lora_rank");
    } else if (key == "o_lora_rank") {
      g.o_lora_rank = ReadInt32(s, "o_lora_rank");
    } else if (key == "o_groups") {
      g.o_groups = ReadInt32(s, "o_groups");
    } else if (key == "swiglu_limit") {
      g.swiglu_limit = ReadFloat(s, "swiglu_limit");
    } else if (key == "rms_norm_eps") {
      g.rms_norm_eps = ReadFloat(s, "rms_norm_eps");
    } else if (key == "tie_word_embeddings") {
      g.tie_word_embeddings = ReadBool(s, "tie_word_embeddings");
    } else if (key == "max_position_embeddings") {
      g.max_position_embeddings = ReadInt32(s, "max_position_embeddings");
    } else if (key == "rope_theta") {
      g.rope_theta = ReadFloat(s, "rope_theta");
    } else if (key == "compress_rope_theta") {
      g.compress_rope_theta = ReadFloat(s, "compress_rope_theta");
    } else if (key == "rope_scaling") {
      ParseRopeScaling(s, g);
    } else if (key == "n_routed_experts") {
      g.n_routed_experts = ReadInt32(s, "n_routed_experts");
    } else if (key == "n_shared_experts") {
      g.n_shared_experts = ReadInt32(s, "n_shared_experts");
    } else if (key == "num_experts_per_tok") {
      g.num_experts_per_tok = ReadInt32(s, "num_experts_per_tok");
    } else if (key == "scoring_func") {
      cfg.scoring_func = s.Str();
    } else if (key == "topk_method") {
      cfg.topk_method = s.Str();
    } else if (key == "gate_temp") {
      g.gate_temp = ReadFloat(s, "gate_temp");
    } else if (key == "norm_topk_prob") {
      g.norm_topk_prob = ReadBool(s, "norm_topk_prob");
    } else if (key == "eos_token_id") {
      const auto eos = ReadInt32OrArray(s, "text_config.eos_token_id");
      if (!eos.empty()) {
        cfg.eos_token_ids = eos;
        g.eos_token_id = eos.front();
      }
    } else if (key == "routed_scaling_factor") {
      g.routed_scaling_factor = ReadFloat(s, "routed_scaling_factor");
    } else if (key == "sliding_window") {
      g.sliding_window = ReadInt32(s, "sliding_window");
    } else if (key == "compress_ratios") {
      cfg.compress_ratios = ReadInt32Array(s, "compress_ratios");
    } else if (key == "kv_source_layer_ids") {
      cfg.kv_source_layer_ids = ReadInt32Array(s, "kv_source_layer_ids");
    } else if (key == "index_source_layer_ids") {
      cfg.index_source_layer_ids = ReadInt32Array(s, "index_source_layer_ids");
    } else if (key == "index_n_heads") {
      g.index_n_heads = ReadInt32(s, "index_n_heads");
    } else if (key == "index_head_dim") {
      g.index_head_dim = ReadInt32(s, "index_head_dim");
    } else if (key == "index_topk") {
      g.index_topk = ReadInt32(s, "index_topk");
    } else if (key == "candidate_source_layer_id") {
      g.candidate_source_layer_id = ReadInt32(s, "candidate_source_layer_id");
    } else if (key == "candidate_topk_blocks") {
      g.candidate_topk_blocks = ReadInt32(s, "candidate_topk_blocks");
    } else if (key == "candidate_block_size") {
      g.candidate_block_size = ReadInt32(s, "candidate_block_size");
    } else if (key == "hc_mult") {
      g.hc_mult = ReadInt32(s, "hc_mult");
    } else if (key == "hc_sinkhorn_iters") {
      g.hc_sinkhorn_iters = ReadInt32(s, "hc_sinkhorn_iters");
    } else if (key == "hc_eps") {
      g.hc_eps = ReadFloat(s, "hc_eps");
    } else if (key == "engram_layer_ids") {
      cfg.engram_layer_ids = ReadInt32Array(s, "engram_layer_ids");
    } else if (key == "engram_num_embeddings") {
      cfg.engram_num_embeddings = ReadInt64Array(s);
    } else if (key == "engram_max_ngram_size") {
      g.engram_max_ngram_size = ReadInt32(s, "engram_max_ngram_size");
    } else if (key == "engram_vocab_size") {
      g.engram_vocab_size = ReadInt32(s, "engram_vocab_size");
    } else if (key == "engram_n_heads") {
      g.engram_n_heads = ReadInt32(s, "engram_n_heads");
    } else if (key == "engram_head_dim") {
      g.engram_head_dim = ReadInt32(s, "engram_head_dim");
    } else if (key == "engram_pad_token_id") {
      g.engram_pad_token_id = ReadInt32(s, "engram_pad_token_id");
    } else if (key == "engram_compressed_vocab_size") {
      g.engram_compressed_vocab_size = ReadInt32(s, "engram_compressed_vocab_size");
    } else if (key == "num_nextn_predict_layers") {
      g.num_nextn_predict_layers = ReadInt32(s, "num_nextn_predict_layers");
    } else if (key == "dspark_block_size") {
      g.dspark_block_size = ReadInt32(s, "dspark_block_size");
    } else if (key == "dspark_noise_token_id") {
      g.dspark_noise_token_id = ReadInt32(s, "dspark_noise_token_id");
    } else if (key == "dspark_target_layer_ids") {
      cfg.dspark_target_layer_ids = ReadInt32Array(s, "dspark_target_layer_ids");
    } else if (key == "dspark_markov_rank") {
      g.dspark_markov_rank = ReadInt32(s, "dspark_markov_rank");
    } else if (key == "dspark_n_routed_experts") {
      g.dspark_n_routed_experts = ReadInt32(s, "dspark_n_routed_experts");
    } else if (key == "dspark_num_experts_per_tok") {
      g.dspark_num_experts_per_tok = ReadInt32(s, "dspark_num_experts_per_tok");
    } else if (key == "image_token_id") {
      g.image_token_id = ReadInt32(s, "image_token_id");
    } else {
      s.Skip();
    }
    s.Separator('}');
  }
  s.Expect('}');
}

inline void ParseVisionConfig(st::Scanner& s, DeepseekV41Config& cfg) {
  s.Ws();
  if (s.Peek('n')) {
    s.Skip();
    cfg.has_vision = false;
    return;
  }
  cfg.has_vision = true;
  DeepseekV41VisionGeometry& v = cfg.vision;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (key == "model_type") {
      cfg.vision_model_type = s.Str();
    } else if (key == "num_hidden_layers") {
      v.num_hidden_layers = ReadInt32(s, "vision_config.num_hidden_layers");
    } else if (key == "hidden_size") {
      v.hidden_size = ReadInt32(s, "vision_config.hidden_size");
    } else if (key == "num_attention_heads") {
      v.num_attention_heads = ReadInt32(s, "vision_config.num_attention_heads");
    } else if (key == "intermediate_size") {
      v.intermediate_size = ReadInt32(s, "vision_config.intermediate_size");
    } else if (key == "patch_size") {
      v.patch_size = ReadInt32(s, "vision_config.patch_size");
    } else if (key == "rope_theta") {
      v.rope_theta = ReadFloat(s, "vision_config.rope_theta");
    } else if (key == "downsample_ratio") {
      v.downsample_ratio = ReadInt32(s, "vision_config.downsample_ratio");
    } else if (key == "max_image_tokens") {
      v.max_image_tokens = ReadInt32(s, "vision_config.max_image_tokens");
    } else if (key == "min_pixels") {
      v.min_pixels = ReadInt32(s, "vision_config.min_pixels");
    } else if (key == "max_wh_ratio") {
      s.Ws();
      if (s.Peek('n')) {
        s.Skip();
        v.max_wh_ratio = 0;
      } else {
        v.max_wh_ratio = ReadInt32(s, "vision_config.max_wh_ratio");
      }
    } else if (key == "rms_norm_eps") {
      v.rms_norm_eps = ReadFloat(s, "vision_config.rms_norm_eps");
    } else {
      s.Skip();
    }
    s.Separator('}');
  }
  s.Expect('}');
}

inline void ParseQuantConfig(st::Scanner& s, DeepseekV41QuantConfig& q) {
  s.Ws();
  if (s.Peek('n')) {
    s.Skip();
    return;
  }
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (key == "quant_method") {
      q.quant_method = s.Str();
    } else if (key == "bits") {
      q.bits = s.Real();
    } else if (key == "head_bits") {
      q.head_bits = ReadInt32(s, "quantization_config.head_bits");
    } else if (key == "vision_bits") {
      q.vision_bits = ReadInt32(s, "quantization_config.vision_bits");
    } else if (key == "mtp_bits") {
      q.mtp_bits = s.Real();
      if (!std::isfinite(q.mtp_bits) || q.mtp_bits < 0.0 || q.mtp_bits > 16.0) {
        throw std::runtime_error("deepseek_v41 config: quantization_config.mtp_bits out of range");
      }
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

inline void ValidateDeepseekV41Config(const DeepseekV41Config& cfg) {
  if (cfg.model_type != kDeepseekV41ModelType && cfg.model_type != kDeepseekV41TextModelType) {
    throw std::runtime_error("deepseek_v41 config: unsupported model_type \"" + cfg.model_type + "\"");
  }
  if (!cfg.text_model_type.empty() && cfg.text_model_type != kDeepseekV41TextModelType &&
      cfg.text_model_type != kDeepseekV41ModelType) {
    throw std::runtime_error("deepseek_v41 config: unsupported text_config.model_type \"" + cfg.text_model_type + "\"");
  }
  if (!cfg.geom.IsValid()) {
    throw std::runtime_error("deepseek_v41 config: invalid text geometry");
  }
  if (cfg.has_vision && !cfg.vision.IsValid()) {
    throw std::runtime_error("deepseek_v41 config: invalid vision geometry");
  }
  if (cfg.has_vision && cfg.vision.AlignerInDim() < cfg.geom.hidden_size) {
    throw std::runtime_error("deepseek_v41 config: vision aligner input width is smaller than text hidden_size");
  }
  if (cfg.scoring_func != "sqrtsoftplus" && cfg.scoring_func != "sigmoid" && cfg.scoring_func != "softmax") {
    throw std::runtime_error("deepseek_v41 config: unsupported scoring_func \"" + cfg.scoring_func + "\"");
  }
  if (!cfg.topk_method.empty() && cfg.topk_method != "noaux_tc") {
    throw std::runtime_error("deepseek_v41 config: unsupported topk_method \"" + cfg.topk_method + "\"");
  }
  if (cfg.compress_ratios.size() < static_cast<size_t>(cfg.geom.num_hidden_layers)) {
    throw std::runtime_error("deepseek_v41 config: compress_ratios shorter than num_hidden_layers");
  }
  for (int r : cfg.compress_ratios) {
    if (r < 0 || r > 16) {
      throw std::runtime_error("deepseek_v41 config: compress_ratios entry out of range");
    }
  }
  // Check kv_source_layer_ids sorted, unique, in range, positive compress_ratio, and subset of index_source_layer_ids.
  std::set<int> index_set(cfg.index_source_layer_ids.begin(), cfg.index_source_layer_ids.end());
  int prev = -1;
  for (int id : cfg.kv_source_layer_ids) {
    if (id < 0 || id >= cfg.geom.num_hidden_layers || id <= prev) {
      throw std::runtime_error("deepseek_v41 config: kv_source_layer_ids must be strictly increasing in [0, n_layers)");
    }
    if (cfg.CompressRatio(id) <= 0) {
      throw std::runtime_error("deepseek_v41 config: kv_source_layer_id must have compress_ratio > 0");
    }
    if (!index_set.count(id)) {
      throw std::runtime_error("deepseek_v41 config: every kv_source_layer_id must appear in index_source_layer_ids");
    }
    prev = id;
  }
  prev = -1;
  for (int id : cfg.index_source_layer_ids) {
    if (id < 0 || id >= cfg.geom.num_hidden_layers || id <= prev) {
      throw std::runtime_error("deepseek_v41 config: index_source_layer_ids must be strictly increasing in [0, n_layers)");
    }
    if (cfg.CompressRatio(id) <= 0 || cfg.ActiveKvSourceFor(id) < 0) {
      throw std::runtime_error("deepseek_v41 config: index_source_layer_id requires an active KV source");
    }
    prev = id;
  }
  if (cfg.geom.candidate_source_layer_id >= 0) {
    if (!index_set.count(cfg.geom.candidate_source_layer_id)) {
      throw std::runtime_error("deepseek_v41 config: candidate_source_layer_id must be an index source layer");
    }
    const int cand_ratio = cfg.CompressRatio(cfg.geom.candidate_source_layer_id);
    for (int id : cfg.index_source_layer_ids) {
      if (id > cfg.geom.candidate_source_layer_id && cfg.CompressRatio(id) != cand_ratio) {
        throw std::runtime_error(
            "deepseek_v41 config: downstream index_source_layer_id must share candidate_source compress_ratio");
      }
    }
  }
  // Every layer with compress_ratio > 0 must have an active KV source and active index source <= layer_id.
  for (int l = 0; l < cfg.geom.num_hidden_layers; ++l) {
    const int r = cfg.CompressRatio(l);
    if (r > 0) {
      const int src = cfg.ActiveKvSourceFor(l);
      if (src < 0 || cfg.CompressRatio(src) != r) {
        throw std::runtime_error("deepseek_v41 config: layer compress_ratio must match its active kv_source layer");
      }
    }
  }
  if (cfg.engram_layer_ids.size() != cfg.engram_num_embeddings.size()) {
    throw std::runtime_error("deepseek_v41 config: engram_layer_ids and engram_num_embeddings length mismatch");
  }
  if (!cfg.engram_layer_ids.empty() && (cfg.geom.engram_max_ngram_size <= 1 || cfg.geom.engram_n_heads <= 0)) {
    throw std::runtime_error("deepseek_v41 config: engram_layer_ids requires engram_max_ngram_size > 1 and engram_n_heads > 0");
  }
  std::set<int> engram_seen;
  for (size_t i = 0; i < cfg.engram_layer_ids.size(); ++i) {
    if (cfg.engram_layer_ids[i] < 0 || cfg.engram_layer_ids[i] >= cfg.geom.num_hidden_layers) {
      throw std::runtime_error("deepseek_v41 config: engram_layer_id out of range");
    }
    if (!engram_seen.insert(cfg.engram_layer_ids[i]).second) {
      throw std::runtime_error("deepseek_v41 config: duplicate engram_layer_id");
    }
    if (cfg.engram_num_embeddings[i] <= 0) {
      throw std::runtime_error("deepseek_v41 config: engram_num_embeddings must be positive");
    }
  }
  if (cfg.geom.num_nextn_predict_layers > 0) {
    if (cfg.geom.dspark_block_size <= 0) {
      throw std::runtime_error("deepseek_v41 config: dspark_block_size must be positive when num_nextn_predict_layers > 0");
    }
    if (cfg.dspark_target_layer_ids.empty() ||
        cfg.dspark_target_layer_ids.size() > static_cast<size_t>(kMaxDeepseekV41DsparkTargets)) {
      throw std::runtime_error("deepseek_v41 config: dspark_target_layer_ids count out of range");
    }
    for (int tid : cfg.dspark_target_layer_ids) {
      if (tid < 0 || tid >= cfg.geom.num_hidden_layers) {
        throw std::runtime_error("deepseek_v41 config: dspark_target_layer_id out of range");
      }
    }
    const int d_e = cfg.geom.dspark_n_routed_experts > 0 ? cfg.geom.dspark_n_routed_experts : cfg.geom.n_routed_experts;
    const int d_k =
        cfg.geom.dspark_num_experts_per_tok > 0 ? cfg.geom.dspark_num_experts_per_tok : cfg.geom.num_experts_per_tok;
    if (d_k <= 0 || d_k > d_e) {
      throw std::runtime_error("deepseek_v41 config: dspark_num_experts_per_tok exceeds dspark_n_routed_experts");
    }
  }
  if (cfg.quant.quant_method == "exl3" && !cfg.quant.codebook.empty() && cfg.quant.codebook != "mul1") {
    throw std::runtime_error("deepseek_v41 config: unsupported EXL3 codebook \"" + cfg.quant.codebook + "\"");
  }
}

}  // namespace detail

inline DeepseekV41Config ParseDeepseekV41ConfigJson(std::string_view json, const std::string& file = "config.json") {
  DeepseekV41Config cfg;
  cfg.model_type.clear();
  cfg.text_model_type.clear();
  cfg.eos_token_ids.clear();
  cfg.has_vision = false;
  bool has_text_config = false;
  std::vector<int> top_eos_ids;

  st::Scanner s(json, file, /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (key == "model_type") {
      cfg.model_type = s.Str();
    } else if (key == "architectures") {
      cfg.architectures = detail::ReadStringArray(s);
    } else if (key == "bos_token_id") {
      cfg.geom.bos_token_id = detail::ReadInt32(s, "bos_token_id");
    } else if (key == "eos_token_id") {
      top_eos_ids = detail::ReadInt32OrArray(s, "eos_token_id");
    } else if (key == "pad_token_id") {
      cfg.geom.pad_token_id = detail::ReadInt32(s, "pad_token_id");
    } else if (key == "image_token_id") {
      cfg.geom.image_token_id = detail::ReadInt32(s, "image_token_id");
    } else if (key == "text_config") {
      has_text_config = true;
      detail::ParseTextFields(s, cfg);
    } else if (key == "vision_config") {
      detail::ParseVisionConfig(s, cfg);
    } else if (key == "quantization_config") {
      detail::ParseQuantConfig(s, cfg.quant);
    } else {
      s.Skip();
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();

  // Support flat deepseek_v41_text configs where text fields sit at top level.
  if (!has_text_config && cfg.model_type == kDeepseekV41TextModelType) {
    st::Scanner flat(json, file, /*recover=*/true);
    detail::ParseTextFields(flat, cfg);
    cfg.model_type = std::string(kDeepseekV41TextModelType);
  }
  if (cfg.eos_token_ids.empty() && !top_eos_ids.empty()) {
    cfg.eos_token_ids = std::move(top_eos_ids);
    cfg.geom.eos_token_id = cfg.eos_token_ids.front();
  }
  if (cfg.eos_token_ids.empty()) {
    cfg.eos_token_ids = {cfg.geom.eos_token_id};
  }
  detail::ValidateDeepseekV41Config(cfg);
  return cfg;
}

inline bool IsDeepseekV41Checkpoint(const std::string& dir) {
  try {
    const std::string text = detail::ReadConfigJsonBounded(dir + "/config.json");
    st::Scanner s(text, dir + "/config.json", /*recover=*/true);
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string key = s.Str();
      s.Expect(':');
      if (key == "model_type") {
        const std::string mt = s.Str();
        return mt == kDeepseekV41ModelType || mt == kDeepseekV41TextModelType;
      }
      s.Skip();
      s.Separator('}');
    }
  } catch (...) {
    return false;
  }
  return false;
}

inline DeepseekV41Config LoadDeepseekV41Config(const std::string& dir) {
  const std::string path = dir + "/config.json";
  return ParseDeepseekV41ConfigJson(detail::ReadConfigJsonBounded(path), path);
}

}  // namespace crucible::deepseekv41
