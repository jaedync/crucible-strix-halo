// SPDX-License-Identifier: Apache-2.0
// Pure-host checkpoint family detection and fail-closed config.json parser for Muse-Glimmer-1.5.
#pragma once

#include "../../exl3/safetensors.h"
#include "geometry.h"

#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::muse_glimmer {

inline std::string ReadConfigFileBounded(const std::string& path) {
  constexpr size_t kMaxConfigBytes = 1ULL << 20;
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("muse_glimmer: cannot open " + path);
  std::string text;
  char buf[4096];
  while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
    const size_t got = static_cast<size_t>(f.gcount());
    if (text.size() + got > kMaxConfigBytes) {
      throw std::runtime_error("muse_glimmer: config.json exceeds 1 MiB limit: " + path);
    }
    text.append(buf, got);
  }
  return text;
}

inline int ConfigInt32(st::Scanner& s, const char* field) {
  const double v = s.Real();
  if (!(v >= double(std::numeric_limits<int>::min()) && v <= double(std::numeric_limits<int>::max())) ||
      v != std::floor(v)) {
    throw std::runtime_error(std::string("muse_glimmer: field ") + field + " is not a 32-bit integer");
  }
  return int(v);
}

inline bool ConfigBool(st::Scanner& s) {
  const bool t = s.Peek('t');
  if (!t && !s.Peek('f')) throw std::runtime_error("muse_glimmer: expected JSON boolean");
  s.Skip();
  return t;
}

inline bool IsMuseGlimmerCheckpoint(const std::string& dir) noexcept {
  try {
    const std::string text = ReadConfigFileBounded(dir + "/config.json");
    st::Scanner s(text, dir + "/config.json", /*recover=*/true);
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string key = s.Str();
      s.Expect(':');
      if (key == "model_type" && s.Peek('"')) {
        const std::string mt = s.Str();
        if (mt == "muse_glimmer" || mt == "muse_glimmer_text") return true;
      } else if (key == "architectures" && s.Peek('[')) {
        s.Expect('[');
        while (!s.Peek(']')) {
          if (s.Peek('"')) {
            const std::string arch = s.Str();
            if (arch == "MuseGlimmerForConditionalGeneration" || arch == "MuseGlimmerForCausalLM") return true;
          } else {
            s.Skip();
          }
          s.Separator(']');
        }
        s.Expect(']');
      } else {
        s.Skip();
      }
      s.Separator('}');
    }
    return false;
  } catch (...) {
    return false;
  }
}

// Fail-closed config.json parser for Muse-Glimmer target checkpoints (nested text_config or flat text config).
inline MuseGlimmerGeometry ParseMuseGlimmerConfigText(const std::string& text,
                                                      const std::string& origin = "config.json") {
  MuseGlimmerGeometry g = kMuseGlimmer15_30B;
  bool model_type_ok = false;
  bool seen_text = false;
  bool act_ok = true;
  bool bias_ok = true;
  bool untied_ok = true;
  bool rope_type_ok = true;
  std::vector<std::string> layer_types;
  std::vector<double> layer_rope_theta;

  auto parse_text_obj = [&](st::Scanner& sc) {
    seen_text = true;
    std::set<std::string> seen;
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string key = sc.Str();
      sc.Expect(':');
      if (!seen.insert(key).second) throw std::runtime_error("muse_glimmer: duplicate text_config key " + key);
      if (key == "model_type") {
        const std::string mt = sc.Str();
        if (mt == "muse_glimmer_text" || mt == "muse_glimmer") model_type_ok = true;
        else throw std::runtime_error("muse_glimmer: unsupported text model_type " + mt);
      } else if (key == "hidden_size") g.hidden = ConfigInt32(sc, "hidden_size");
      else if (key == "intermediate_size") g.intermediate = ConfigInt32(sc, "intermediate_size");
      else if (key == "num_hidden_layers") g.layers = ConfigInt32(sc, "num_hidden_layers");
      else if (key == "num_attention_heads") g.q_heads = ConfigInt32(sc, "num_attention_heads");
      else if (key == "num_key_value_heads") g.kv_heads = ConfigInt32(sc, "num_key_value_heads");
      else if (key == "head_dim") g.head_dim = ConfigInt32(sc, "head_dim");
      else if (key == "vocab_size") g.vocab = ConfigInt32(sc, "vocab_size");
      else if (key == "sliding_window") g.sliding_window = ConfigInt32(sc, "sliding_window");
      else if (key == "max_position_embeddings") g.max_context = ConfigInt32(sc, "max_position_embeddings");
      else if (key == "bos_token_id") g.bos = ConfigInt32(sc, "bos_token_id");
      else if (key == "eos_token_id") {
        if (sc.Peek('[')) {
          const auto arr = sc.IntArray();
          if (!arr.empty()) g.eos = int(arr[0]);
        } else {
          g.eos = ConfigInt32(sc, "eos_token_id");
        }
      } else if (key == "pad_token_id") g.pad = ConfigInt32(sc, "pad_token_id");
      else if (key == "rms_norm_eps") g.rms_norm_eps = float(sc.Real());
      else if (key == "post_norm_eps") g.post_norm_eps = float(sc.Real());
      else if (key == "qk_scale_factor") g.qk_scale_factor = float(sc.Real());
      else if (key == "output_multiplier") g.output_multiplier = float(sc.Real());
      else if (key == "final_logit_softcapping") g.final_logit_softcap = float(sc.Real());
      else if (key == "hidden_activation" || key == "hidden_act") act_ok = (sc.Str() == "silu");
      else if (key == "attention_bias") bias_ok = !ConfigBool(sc);
      else if (key == "tie_word_embeddings") untied_ok = !ConfigBool(sc);
      else if (key == "rope_parameters") {
        auto parse_rope_leaf = [&](st::Scanner& rs, bool is_full) {
          rs.Expect('{');
          while (!rs.Peek('}')) {
            const std::string sub = rs.Str();
            rs.Expect(':');
            if (sub == "rope_theta") {
              const double th = rs.Real();
              if (is_full) {
                if (th != 0.0) rope_type_ok = false;
              } else {
                g.rope_theta = float(th);
              }
            } else if (sub == "rope_type") {
              if (rs.Str() != "default") rope_type_ok = false;
            } else {
              rs.Skip();
            }
            rs.Separator('}');
          }
          rs.Expect('}');
        };
        sc.Expect('{');
        while (!sc.Peek('}')) {
          const std::string rk = sc.Str();
          sc.Expect(':');
          if (rk == "rope_theta") g.rope_theta = float(sc.Real());
          else if (rk == "rope_type") {
            if (sc.Str() != "default") rope_type_ok = false;
          } else if (rk == "sliding_attention" && sc.Peek('{')) {
            parse_rope_leaf(sc, /*is_full=*/false);
          } else if (rk == "full_attention" && sc.Peek('{')) {
            parse_rope_leaf(sc, /*is_full=*/true);
          } else {
            sc.Skip();
          }
          sc.Separator('}');
        }
        sc.Expect('}');
      } else if (key == "layer_types") {
        layer_types.clear();
        sc.Expect('[');
        while (!sc.Peek(']')) {
          layer_types.push_back(sc.Str());
          sc.Separator(']');
        }
        sc.Expect(']');
      } else if (key == "layer_rope_theta") {
        layer_rope_theta.clear();
        sc.Expect('[');
        while (!sc.Peek(']')) {
          layer_rope_theta.push_back(sc.Real());
          sc.Separator(']');
        }
        sc.Expect(']');
      } else {
        sc.Skip();
      }
      sc.Separator('}');
    }
    sc.Expect('}');
  };

  st::Scanner s(text, origin, /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (key == "model_type") {
      const std::string mt = s.Str();
      if (mt == "muse_glimmer" || mt == "muse_glimmer_text") model_type_ok = true;
    } else if (key == "text_config" && s.Peek('{')) {
      parse_text_obj(s);
    } else {
      s.Skip();
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();

  if (!seen_text) {
    // Support flat muse_glimmer_text config.json too.
    st::Scanner flat(text, origin, /*recover=*/true);
    parse_text_obj(flat);
    flat.Finish();
  }

  auto require = [](bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(std::string("muse_glimmer: unsupported config: ") + msg);
  };
  require(model_type_ok, "model_type must be muse_glimmer or muse_glimmer_text");
  require(act_ok, "hidden_activation must be silu");
  require(bias_ok, "attention_bias must be false");
  require(untied_ok, "tie_word_embeddings must be false");
  require(rope_type_ok, "rope_parameters.rope_type must be default");
  require(g.IsValid(), "geometry failed validation");

  if (!layer_types.empty()) {
    require(int(layer_types.size()) == g.layers, "layer_types length mismatch");
    for (int l = 0; l < g.layers; ++l) {
      const char* want = g.IsFullAttn(l) ? "full_attention" : "sliding_attention";
      if (layer_types[size_t(l)] != want) {
        throw std::runtime_error("muse_glimmer: layer_types does not match 3:1 sliding/full schedule at layer " +
                                 std::to_string(l));
      }
    }
  }
  if (!layer_rope_theta.empty()) {
    require(int(layer_rope_theta.size()) == g.layers, "layer_rope_theta length mismatch");
    for (int l = 0; l < g.layers; ++l) {
      const double got = layer_rope_theta[size_t(l)];
      if (g.IsFullAttn(l)) {
        if (got != 0.0) {
          throw std::runtime_error("muse_glimmer: expected NoPE (theta=0) on full-attention layer " +
                                   std::to_string(l));
        }
      } else {
        if (!(got > 0.0) || std::fabs(float(got) - g.rope_theta) > 1e-2f * g.rope_theta) {
          throw std::runtime_error("muse_glimmer: unexpected layer_rope_theta on sliding layer " + std::to_string(l));
        }
      }
    }
  }
  return g;
}

inline MuseGlimmerGeometry ParseMuseGlimmerConfigJson(const std::string& path) {
  return ParseMuseGlimmerConfigText(ReadConfigFileBounded(path), path);
}

namespace detail {

inline void RequireVisionField(bool ok, const std::string& name) {
  if (!ok) throw std::runtime_error("muse_glimmer: invalid or missing vision field: " + name);
}

template<class Reader>
inline void ReadVisionObject(st::Scanner& s, std::initializer_list<const char*> required, Reader read) {
  std::set<std::string> seen;
  s.Expect('{');
  while (!s.Peek('}')) {
    auto name = s.Str();
    RequireVisionField(seen.insert(name).second, name);
    s.Expect(':');
    read(name);
    s.Separator('}');
  }
  s.Expect('}');
  for (auto name : required) RequireVisionField(seen.contains(name), name);
}

inline void ReadVisionRope(st::Scanner& s) {
  ReadVisionObject(s, {"rope_type", "rope_theta"}, [&](const std::string& key) {
    if (key == "rope_type") {
      // The original pack spells HF's axial RoPE implementation "default".
      const auto type = s.Str();
      RequireVisionField(type == "default" || type == "axial", key);
    } else if (key == "rope_theta") RequireVisionField(s.Real() == VisionGeometry::theta, key);
    else throw std::runtime_error("muse_glimmer: unsupported vision RoPE parameter " + key);
  });
}

inline void ReadVisionTower(st::Scanner& s, const VisionGeometry& v) {
  ReadVisionObject(s, {"model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                       "patch_size", "patch_temporal", "merge_size", "pos_emb_height", "pos_emb_width", "layer_types",
                       "max_position_embeddings", "layer_norm_eps", "hidden_act", "use_ij_pos_encoding", "rope_parameters"},
                   [&](const std::string& key) {
    auto check = [&](int expected) { RequireVisionField(s.Int() == expected, key); };
    if (key == "model_type") RequireVisionField(s.Str() == "muse_glimmer_vision", key);
    else if (key == "hidden_size") check(v.hidden);
    else if (key == "intermediate_size") check(v.intermediate);
    else if (key == "num_hidden_layers") check(v.layers);
    else if (key == "num_attention_heads") check(v.q_heads);
    else if (key == "head_dim") check(v.HeadDim());
    else if (key == "patch_size") check(v.patch);
    else if (key == "patch_temporal") check(2);
    else if (key == "merge_size") check(v.merge);
    else if (key == "pos_emb_height" || key == "pos_emb_width") check(v.side);
    else if (key == "max_position_embeddings") check(v.side * v.side);
    else if (key == "layer_norm_eps") RequireVisionField(float(s.Real()) == v.eps, key);
    else if (key == "hidden_act") RequireVisionField(s.Str() == "gelu", key);
    else if (key == "use_ij_pos_encoding") RequireVisionField(ConfigBool(s), key);
    else if (key == "rope_parameters") ReadVisionRope(s);
    else if (key == "layer_types") {
      s.Expect('[');
      for (int i = 0; i < v.layers; ++i) {
        if (i) s.Expect(',');
        RequireVisionField(s.Str() == (v.Full(i) ? "full_attention" : "window_attention"), key);
      }
      s.Expect(']');
    } else s.Skip();
  });
}

}  // namespace detail

// Parse separately so text-only loading never depends on the vision section.
inline VisionGeometry ParseVisionConfig(const std::string& json, const MuseGlimmerGeometry& text) {
  const auto v = text == kMuseGlimmerTiny ? kTinyVision : kMuseVision;
  using detail::RequireVisionField;
  RequireVisionField(text.hidden == v.text && text.vocab > v.image_id && text.rms_norm_eps == v.eps, "text_config");
  st::Scanner s(json, "config.json", /*recover=*/true);
  detail::ReadVisionObject(s, {"model_type", "vision_config", "image_token_id", "video_token_id", "projector_hidden_size",
                               "out_hidden_size", "projector_hidden_act"}, [&](const std::string& key) {
    if (key == "model_type") RequireVisionField(s.Str() == "muse_glimmer", key);
    else if (key == "vision_config") detail::ReadVisionTower(s, v);
    else if (key == "image_token_id") RequireVisionField(s.Int() == v.image_id, key);
    else if (key == "video_token_id") RequireVisionField(s.Int() == v.video_id, key);
    else if (key == "projector_hidden_size") RequireVisionField(s.Int() == v.projector, key);
    else if (key == "out_hidden_size") RequireVisionField(s.Int() == v.hidden * 4, key);
    else if (key == "projector_hidden_act") RequireVisionField(s.Str() == "gelu", key);
    else s.Skip();
  });
  s.Finish();
  return v;
}

}  // namespace crucible::muse_glimmer
