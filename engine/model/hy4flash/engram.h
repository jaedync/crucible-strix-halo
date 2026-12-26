#pragma once

#include <filesystem>
#include <memory>

#include "../../exl3/host_exl3.h"
#include "schema.h"

namespace crucible::hy4flash {

using EngramRow = std::array<float, kChannels>;
using EngramRows = std::array<EngramRow, kEngramHeads>;
using TokenWindow = std::array<int, 3>;  // current, previous, oldest; left pad with kPad
using Multipliers = std::array<uint64_t, 3>;
using RowIds = std::array<uint64_t, kEngramHeads>;
inline constexpr int kPackedWords = 1 + kChannels / 4;

struct EngramHash {
  Moduli primes;
  Multipliers multipliers;
  std::vector<int32_t> map;

  TokenWindow Map(const TokenWindow& tokens) const {
    TokenWindow result;
    for (size_t i = 0; i < tokens.size(); ++i) {
      const int id = tokens[i];
      Require(id >= 0 && id < kVocab, "token");
      result[i] = map.at(size_t(id) < map.size() ? id : kPad);
    }
    return result;
  }

  RowIds Rows(const TokenWindow& tokens) const {
    const auto ids = Map(tokens);
    const uint64_t two = ids[0] * multipliers[0] ^ ids[1] * multipliers[1];
    const uint64_t three = two ^ ids[2] * multipliers[2];
    RowIds result;
    uint64_t base = 0;
    for (int h = 0; h < kEngramHeads; ++h) {
      result[h] = base + (h < 8 ? two : three) % primes[h];
      base += primes[h];
    }
    return result;
  }
};

inline EngramHash MakeHash(const Hy4FlashConfig& cfg, size_t slot, std::vector<int32_t> map) {
  Require(map.size() > kPad && map.size() <= kVocab, "lookup_table length");
  const auto [lo, hi] = std::minmax_element(map.begin(), map.end());
  Require(*lo >= 0 && *hi < kVocab, "lookup_table range");
  const uint64_t bound = INT64_MAX / (uint64_t(*hi) + 1) / 2;
  engram::NumPyPcg64 rng(10007 * (kEngramLayers.at(slot) + 1));
  Multipliers multipliers;
  for (auto& m : multipliers) m = rng.BoundedU64(bound) * 2 + 1;
  for (auto p : cfg.primes.at(slot)) Require(p > 0 && p <= 10313201, "Engram modulus");
  return {cfg.primes[slot], multipliers, std::move(map)};
}

// Unlike GEMM tiles, these are 96-symbol tail-biting rings. Each state ends at the current nibble.
inline EngramRow DecodeK4(const uint16_t* words, const EngramRow& bias) {
  const float scale = exl3_host::HalfBitsToF32(words[0]);
  auto symbol = [&](int i) { return (words[1 + i / 4] >> (4 * (i % 4))) & 15; };
  EngramRow row;
  for (int i = 0; i < kChannels; ++i) {
    unsigned state = 0;
    for (int j = 0; j < 4; ++j) state |= symbol((i + kChannels - j) % kChannels) << (4 * j);
    row[i] = exl3_host::DecodeMul1State(state) * scale + bias[i];
  }
  return row;
}

inline EngramRow ReadRow(st::Checkpoint& file, const std::string& name, uint64_t row,
                         bool packed, const EngramRow& bias) {
  const auto& info = file.Info(name);
  const int width = packed ? kPackedWords : kChannels;
  Require(info.dtype == (packed ? "I16" : "BF16") && info.shape.size() == 2 && info.shape[1] == width &&
          row < uint64_t(info.shape[0]), name);
  std::array<uint16_t, kChannels> words;
  file.ReadRange(name, row * width * 2, words.data(), width * 2);
  if (packed) return DecodeK4(words.data(), bias);
  EngramRow values;
  std::transform(words.begin(), words.end(), values.begin(), exl3_host::Bf16BitsToF32);
  return values;
}

inline void CheckTableMetadata(const std::filesystem::path& path, const Hy4FlashConfig& cfg) {
  std::ifstream file(path, std::ios::binary);
  uint64_t size = 0;
  Require(bool(file.read(reinterpret_cast<char*>(&size), 8)) && size <= (1 << 20), "Engram header");
  std::string json(size, char{});
  Require(bool(file.read(json.data(), std::streamsize(size))), "Engram header");
  const config::Fields header(json);
  const config::Fields metadata(header.Get("__metadata__"));
  metadata.Text("format", "exl3_ngram_trellis");
  metadata.Text("version", "1");
  metadata.Text("K", "4");
  metadata.Text("codebook", "mul1");
  metadata.Text("row_dim", "96");
  int64_t total = 0;
  for (size_t slot = 0; slot < kEngramLayers.size(); ++slot) total += cfg.Rows(slot);
  metadata.Text("rows", std::to_string(total));
}

class EngramTable {
 public:
  // Only four official shards are needed. Header mappings stay on the host.
  EngramTable(st::Checkpoint& backbone, const Hy4FlashConfig& cfg, const std::filesystem::path& root,
              const std::filesystem::path& bf16_dir = {})
      : packed_(bf16_dir.empty()), files_((packed_ ? root : bf16_dir).string(), st::Checkpoint::Unindexed{}) {
    if (packed_) {
      CheckTableMetadata(root / "ngram_embedding.safetensors", cfg);
      files_.AddFile("ngram_embedding.safetensors");
    } else {
      for (auto shard : {"00102", "00072", "00040", "00001"})
        files_.AddFile(std::string("model-") + shard + "-of-00132.safetensors");
    }
    for (size_t i = 0; i < layers_.size(); ++i) {
      const auto layer = "model.layers." + std::to_string(kEngramLayers[i]) + ".engram_layer.";
      const auto key = layer + "multi_head_embedding.embedding.";
      auto& data = layers_[i];
      data.name = key + (packed_ ? "trellis" : "weight");
      const int width = packed_ ? kPackedWords : kChannels;
      files_.Require(data.name, {packed_ ? "I16" : "BF16"}, {cfg.Rows(i), width});
      backbone.Require(layer + "lookup_table", {"I32"}, {kVocab});
      std::vector<int32_t> map(kVocab);
      backbone.ReadBytes(layer + "lookup_table", map.data(), map.size() * sizeof(int32_t));
      data.hash = MakeHash(cfg, i, std::move(map));
      if (packed_) CheckAux(key, data);
    }
  }

  EngramRows Lookup(size_t slot, const TokenWindow& window) {
    const auto& data = layers_.at(slot);
    const auto ids = data.hash.Rows(window);
    EngramRows rows;
    for (int h = 0; h < kEngramHeads; ++h) rows[h] = ReadRow(files_, data.name, ids[h], packed_, data.bias[h]);
    return rows;
  }

 private:
  struct Layer {
    EngramHash hash;
    std::string name;
    EngramRows bias{};
  };

  void CheckAux(const std::string& key, Layer& data) {
    Moduli sizes, offsets;
    Multipliers multipliers;
    std::array<uint16_t, kEngramHeads * kChannels> bias;
    const auto read = [&](const std::string& suffix, auto& values) {
      files_.Require(key + suffix, {"I64"}, {int64_t(values.size())});
      files_.ReadBytes(key + suffix, values.data(), sizeof(values));
    };
    read("head_vocab_sizes", sizes);
    read("head_offsets", offsets);
    read("layer_multipliers", multipliers);
    Require(sizes == data.hash.primes && multipliers == data.hash.multipliers, key + "hash parameters");
    files_.Require(key + "head_bias", {"F16"}, {kEngramHeads, kChannels});
    files_.ReadBytes(key + "head_bias", bias.data(), sizeof(bias));
    int64_t base = 0;
    for (int h = 0; h < kEngramHeads; ++h) {
      Require(offsets[h] == base, key + "head_offsets");
      base += sizes[h];
      for (int j = 0; j < kChannels; ++j)
        data.bias[h][j] = exl3_host::HalfBitsToF32(bias[h * kChannels + j]);
    }
  }

  bool packed_;
  st::Checkpoint files_;
  std::array<Layer, 4> layers_;
};

}  // namespace crucible::hy4flash
