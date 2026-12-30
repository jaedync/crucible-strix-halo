#pragma once

#include "tiny.h"

#include <cassert>
#include <filesystem>

namespace crucible::hy4flash::test {

// Tiny disk fixtures use the production range reader and tensor names, with 17 rows per hash head.
struct Shard {
  std::ostringstream header;
  std::vector<uint8_t> bytes;
  void Add(const std::string& name, const char* dtype, const std::string& dims, const auto& data) {
    const auto* src = reinterpret_cast<const uint8_t*>(data.data());
    const size_t start = bytes.size();
    bytes.insert(bytes.end(), src, src + sizeof(data[0]) * data.size());
    if (start) header << ',';
    header << '"' << name << R"(":{"dtype":")" << dtype << R"(","shape":[)" << dims
           << R"(],"data_offsets":[)" << start << ',' << bytes.size() << "]}";
  }
  void Write(const std::filesystem::path& path, bool metadata = false, int packed_k = 4) const {
    std::string json = "{" + header.str();
    if (metadata) json += R"(,"__metadata__":{"format":"exl3_ngram_trellis","version":"1","K":")" +
                          std::to_string(packed_k) + R"(","codebook":"mul1","row_dim":"96","rows":"1088"})";
    json += "}";
    uint64_t size = json.size();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&size), 8) << json;
    out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    out.close();
    assert(out);
  }
};

inline void TestProjection(const std::filesystem::path& dir) {
  Shard shard;
  shard.Add("p.suh", "F16", "128", std::vector<uint16_t>(128, 0x3c00));
  shard.Add("p.svh", "F16", "128", std::vector<uint16_t>(128, 0x3800));
  shard.Add("p.mul1", "I32", "", std::array{kMul1});
  shard.Add("p.trellis", "I16", "8,8,64", std::vector<uint16_t>(4096, 0x1234));
  shard.Write(dir / "projection.safetensors");
  st::Checkpoint ck(dir.string(), st::Checkpoint::Unindexed{});
  ck.AddFile("projection.safetensors");
  const auto mat = LoadProjection(ck, "p", 128, 96);
  Vec input(128);
  input[1] = 1;
  const auto y = mat(input);
  assert(y.size() == 96 && std::isfinite(Sum(y)));
  assert(y != mat(Vec(128)));
  ck.Prefetch({"p.svh"}, 1, 256);
  uint16_t scale;
  ck.ReadRange("p.svh", 254, &scale, 2);
  assert(scale == 0x3800);
}

inline void AddTable(Shard& packed, const std::filesystem::path& dense, const std::string& key,
                     const EngramHash& hash, int slot) {
  Moduli offsets;
  for (int h = 0; h < 16; ++h) offsets[h] = h * 17;
  packed.Add(key + "head_vocab_sizes", "I64", "16", hash.primes);
  packed.Add(key + "head_offsets", "I64", "16", offsets);
  packed.Add(key + "layer_multipliers", "I64", "3", hash.multipliers);
  packed.Add(key + "head_bias", "F16", "16,96", std::vector<uint16_t>(1536, 0x3800));
  std::vector<uint16_t> rings(272 * 25), words(272 * kChannels);
  for (int i = 0; i < 272; ++i) {
    rings[i * 25] = 0x3c00;
    rings[i * 25 + 1] = uint16_t(i);
    words[i * kChannels] = exl3_host::F32ToBf16Bits(float(i + slot));
  }
  packed.Add(key + "trellis", "I16", "272,25", rings);
  Shard bf16;
  bf16.Add(key + "weight", "BF16", "272,96", words);
  bf16.Write(dense);
}

inline void TestStreamedForward(EngramTable& dense, EngramTable& quant) {
  Tiny gen(1234);
  auto target = gen.Model();
  const std::array tokens{9, 2, 1};
  auto run = [&](EngramTable& table) {
    std::array<int, 4> count{};
    target.lookup = [&](size_t slot, const TokenWindow& w) {
      ++count.at(slot);
      return table.Lookup(slot, w);
    };
    const auto state = Forward(target, tokens);
    assert(std::isfinite(Sum(state.logits)));
    for (int n : count) assert(n == int(tokens.size()));
    return state.logits;
  };
  const auto bf16 = run(dense);
  assert(bf16 != run(quant));
  assert(bf16 == run(dense));
}

inline void TestTables(const std::filesystem::path& dir) {
  Hy4FlashConfig cfg;
  std::vector<int32_t> map(kVocab);
  std::iota(map.begin(), map.end(), 0);
  std::swap(map[9], map[444]);
  Shard packed, mappings;
  std::array<RowIds, 4> expected;
  constexpr std::array names{"00102", "00072", "00040", "00001"};
  const TokenWindow history{9, 17, 35};
  for (int i = 0; i < 4; ++i) {
    cfg.primes[i].fill(17);
    const std::string layer = "model.layers." + std::to_string(kEngramLayers[i]) + ".engram_layer.";
    mappings.Add(layer + "lookup_table", "I32", "120832", map);
    const auto hash = MakeHash(cfg, i, map);
    expected[i] = hash.Rows(history);
    const auto path = dir / (std::string("model-") + names[i] + "-of-00132.safetensors");
    AddTable(packed, path, layer + "multi_head_embedding.embedding.", hash, i);
  }
  packed.Write(dir / "ngram_embedding.safetensors", true);
  mappings.Write(dir / "maps.safetensors");
  st::Checkpoint backbone(dir.string(), st::Checkpoint::Unindexed{});
  backbone.AddFile("maps.safetensors");
  EngramTable quant(backbone, cfg, dir), dense(backbone, cfg, dir, dir);
  TestStreamedForward(dense, quant);
  for (int i = 0; i < 4; ++i) {
    const auto bf16 = dense.Lookup(i, history);
    const auto k4 = quant.Lookup(i, history);
    for (int h = 0; h < 16; ++h) {
      const int id = int(expected[i][h]);
      assert(bf16[h][0] == exl3_host::Bf16BitsToF32(exl3_host::F32ToBf16Bits(float(id + i))));
      assert(k4[h][0] == exl3_host::DecodeMul1State(id & 15) + 0.5f);
    }
  }
}

}  // namespace crucible::hy4flash::test
