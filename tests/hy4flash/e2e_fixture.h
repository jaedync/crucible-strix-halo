// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../engine/model/hy4flash/weights.h"
#include "../../engine/runtime/sha256.h"

#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>

namespace crucible::hy4flash::test {
namespace fs = std::filesystem;

// Exercise the production loader without distributing weights. The backing
// filesystem must support holes: only the headers and small signals use disk.
class SparseShard {
  std::ostringstream header_;
  uint64_t size_ = 0;
  std::vector<std::pair<uint64_t, std::string>> data_;

 public:
  uint64_t Add(const TensorSpec& t) {
    const auto start = size_;
    size_ += std::accumulate(t.shape.begin(), t.shape.end(), st::DtypeBytes(t.dtype), std::multiplies<>());
    header_ << (start ? "," : "{") << '"' << t.name << R"(":{"dtype":")" << t.dtype << R"(","shape":[)";
    for (size_t i = 0; i < t.shape.size(); ++i) header_ << (i ? "," : "") << t.shape[i];
    header_ << R"(],"data_offsets":[)" << start << ',' << size_ << "]}";
    return start;
  }
  void Put(uint64_t at, const auto& values) {
    const size_t n = values.size() * sizeof(values[0]);
    Require(at <= size_ && n <= size_ - at, "fixture data range");
    data_.emplace_back(at, std::string(reinterpret_cast<const char*>(values.data()), n));
  }
  void Write(const fs::path& path, std::string_view metadata = {}) const {
    const auto json = header_.str() + std::string(metadata) + "}";
    const uint64_t length = json.size();
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char*>(&length), sizeof length) << json;
    for (const auto& [at, bytes] : data_) {
      out.seekp(sizeof length + length + at);
      out.write(bytes.data(), bytes.size());
    }
    out.close();
    fs::resize_file(path, sizeof length + length + size_);
  }
};

inline std::vector<int32_t> IdentityMap() {
  std::vector<int32_t> map(kVocab);
  std::iota(map.begin(), map.end(), 0);
  return map;
}

inline void Signals(SparseShard& shard, const TensorSpec& t, uint64_t at) {
  const auto& key = t.name;
  // Text occupies channel 1. Only the visual newline occupies channel 0,
  // which the final norm passes to a nonzero block of the K6 head.
  constexpr std::array<uint16_t, 1> one{0x3c00}, bf_one{0x3f80};
  if (key == "model.embed_tokens.weight") {
    for (int id : {0, 1, 7, 9, kPad}) shard.Put(at + 2 * (uint64_t(id) * kHidden + 1), bf_one);
  } else if (key == "vit.perceive.image_newline" || key == "lm_head.suh") shard.Put(at, one);
  else if (key == "model.norm.weight") shard.Put(at, bf_one);
  else if (key == "lm_head.svh") shard.Put(at, std::vector<uint16_t>(128, one[0]));
  else if (key.ends_with(".input_layernorm.weight") && key.starts_with("model.layers.")) shard.Put(at + 2, bf_one);
  else if (key.ends_with(".kv_a_proj_with_mqa.suh")) shard.Put(at + 2, one);
  else if (key.ends_with(".kv_a_proj_with_mqa.svh")) shard.Put(at, std::vector<uint16_t>(128, one[0]));
  else if (key.ends_with(".kv_a_layernorm.weight")) shard.Put(at, std::vector<uint16_t>(128, bf_one[0]));
  else if (key == "lm_head.trellis" || key.ends_with(".kv_a_proj_with_mqa.trellis")) {
    std::vector<uint16_t> words(8 * t.shape[2]);
    for (size_t i = 0; i < words.size(); ++i) words[i] = uint16_t(i * 3911 + 53);
    shard.Put(at, words);
  }
}

inline void WriteWeights(const fs::path& root) {
  std::ofstream index(root / "model.safetensors.index.json");
  index.exceptions(std::ios::badbit | std::ios::failbit);
  index << R"({"weight_map":{)";
  SparseShard weights, markers, maps;
  // Contiguous markers avoid a filesystem block per expert projection.
  bool first = true;
  WeightSchema schema([&](const TensorSpec& t) {
    const bool mul = t.name.ends_with(".mul1"), lookup = t.name.ends_with(".lookup_table");
    auto& shard = mul ? markers : lookup ? maps : weights;
    const auto at = shard.Add(t);
    if (mul) shard.Put(at, std::array{kMul1});
    else if (lookup) shard.Put(at, IdentityMap());
    else Signals(shard, t, at);
    index << (first ? "" : ",") << '"' << t.name << R"(":")" << (mul ? "markers" : lookup ? "maps" : "weights")
          << R"(.safetensors")";
    first = false;
  });
  schema.Backbone(true);
  schema.Draft();
  index << "}}";
  index.close();
  weights.Write(root / "weights.safetensors");
  markers.Write(root / "markers.safetensors");
  maps.Write(root / "maps.safetensors");
}

inline void WriteTables(const fs::path& root, const Hy4FlashConfig& cfg) {
  constexpr std::array ids{"00102", "00072", "00040", "00001"};
  fs::create_directory(root / "bf16");
  SparseShard packed;
  int64_t total = 0;
  for (int i = 0; i < kEngramLayerCount; ++i) {
    const auto hash = MakeHash(cfg, i, IdentityMap());
    const auto rows = cfg.Rows(i);
    total += rows;
    const auto key = "model.layers." + std::to_string(kEngramLayers[i]) + ".engram_layer.multi_head_embedding.embedding.";
    Moduli offsets;
    std::exclusive_scan(hash.primes.begin(), hash.primes.end(), offsets.begin(), int64_t{0});
    packed.Put(packed.Add({key + "head_vocab_sizes", "I64", {kEngramHeads}}), hash.primes);
    packed.Put(packed.Add({key + "head_offsets", "I64", {kEngramHeads}}), offsets);
    packed.Put(packed.Add({key + "layer_multipliers", "I64", {3}}), hash.multipliers);
    packed.Add({key + "head_bias", "F16", {kEngramHeads, kChannels}});
    packed.Add({key + "trellis", "I16", {rows, kPackedWords}});
    SparseShard dense;
    dense.Add({key + "weight", "BF16", {rows, kChannels}});
    dense.Write(root / "bf16" / (std::string("model-") + ids[i] + "-of-00132.safetensors"));
  }
  packed.Write(root / "ngram_embedding.safetensors",
      R"(,"__metadata__":{"format":"exl3_ngram_trellis","version":"1","codebook":"mul1","K":"4","row_dim":"96","rows":")"
      + std::to_string(total) + R"("})");
}

struct Scratch {
  fs::path root;
  explicit Scratch(const fs::path& dir) {
    auto pattern = fs::absolute(dir / "hy4flash-XXXXXX").string();
    if (!mkdtemp(pattern.data())) throw std::system_error(errno, std::generic_category(), "mkdtemp");
    root = pattern;
  }
  ~Scratch() {
    std::error_code ec;
    fs::remove_all(root, ec);
    if (ec) std::fprintf(stderr, "cannot remove test fixture: %s\n", ec.message().c_str());
  }
};
}  // namespace crucible::hy4flash::test
