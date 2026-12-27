// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vision_fixture {

inline constexpr char kConfigFields[] = R"(
  "image_token_id":248,"video_token_id":247,"projector_hidden_size":128,
  "out_hidden_size":512,"projector_hidden_act":"gelu",
  "vision_config":{"model_type":"muse_glimmer_vision","hidden_size":128,
    "intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":4,
    "layer_norm_eps":1e-5,"hidden_act":"gelu","patch_size":14,"patch_temporal":2,
    "merge_size":2,"pos_emb_height":4,"pos_emb_width":4,"max_position_embeddings":16,
    "use_ij_pos_encoding":true,"rope_parameters":{"rope_type":"default","rope_theta":10000},
    "layer_types":["window_attention","full_attention"]},
)";

template<class Tensor, class Matrix>
void AddWeights(Tensor tensor, Matrix matrix) {
  const std::string root = "model.vision_tower.";
  tensor(root + "patch_embedder.patch_embedding.weight", {128, 1176}, false);
  tensor(root + "patch_embedder.position_embedding_table.weight", {16, 128}, false);
  auto norm = [&](const std::string& name) {
    tensor(name + ".weight", {128}, true);
    tensor(name + ".bias", {128}, false);
  };
  norm(root + "ln_pre");
  norm(root + "ln_post");
  for (int i = 0; i < 2; ++i) {
    const auto layer = root + "layers." + std::to_string(i) + ".";
    norm(layer + "norm1");
    norm(layer + "norm2");
    for (const auto* name : {"attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc1", "mlp.fc2"}) {
      const int in = std::string(name) == "mlp.fc2" ? 256 : 128;
      const int out = std::string(name) == "mlp.fc1" ? 256 : 128;
      matrix(layer + name, in, out);
      tensor(layer + name + ".bias", {out}, false);
    }
  }
  matrix("model.vision_adapter.fc1", 512, 128);
  matrix("model.vision_adapter.fc2", 128, 128);
  matrix("model.vision_projection", 128, 128);
}

inline std::vector<uint8_t> Pixels(int height, int width, int seed) {
  std::vector<uint8_t> rgb(size_t(height) * width * 3);
  for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = uint8_t(i * 37 + i / 31 + seed);
  return rgb;
}

}  // namespace vision_fixture
