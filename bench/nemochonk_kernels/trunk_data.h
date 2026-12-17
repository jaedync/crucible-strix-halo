// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mx8_data.h"
#include <filesystem>

namespace trunk {
struct Matrix {
  std::string name;
  int n,k;
  std::vector<uint16_t> data;
};

// Snapshot 9cd610c3 stores all main-model matrices in the first three shards.
// Check the full header before using the local offsets. The shard loader
// separately checks every payload span against its dtype and dimensions.
template<class F> int Each(const std::filesystem::path& directory, int shard, F visit) {
  constexpr uint64_t lengths[]={0,2132120,2489560,1880672};
  constexpr uint64_t hashes[]={0,0xee1ba19cd5d90812ull,0x369cb060b6a415abull,0xa32bab3a7b12f32full};
  constexpr int counts[]={0,153,144,123};
  if (shard<1 || shard>3) throw std::invalid_argument("expected shard number 1, 2 or 3");
  const auto name="consolidated-0000"+std::to_string(shard)+"-of-00004.safetensors";
  std::ifstream in(directory/name,std::ios::binary|std::ios::ate);
  const std::streamoff bytes=in.tellg();
  uint64_t length=0;
  if (bytes<8 || !in.seekg(0).read(reinterpret_cast<char*>(&length),8) ||
      length!=lengths[shard] || length>uint64_t(bytes-8)) throw std::runtime_error("wrong shard size");
  std::string json(length,'\0');
  if (!in.read(json.data(),length)) throw std::runtime_error("short shard header");
  uint64_t hash=14695981039346656037ull;
  for (unsigned char c:json) hash=(hash^c)*1099511628211ull;
  if (hash!=hashes[shard]) throw std::runtime_error("unexpected checkpoint layout");
  auto index=mx8_data::detail::Tensors(json,bytes-8-length);
  int count=0;
  for (const auto& [key,t]:index) {
    if (!key.starts_with("layers.") || !key.ends_with(".weight") || t.shape.size()!=2 ||
        key.find(".experts.")!=std::string::npos || index.contains(key.substr(0,key.size()-6)+"qscale_weight")) continue;
    if (t.dtype!="BF16" || t.shape[0]>(4 * 3072) || t.shape[1]>3072) throw std::runtime_error("unexpected BF16 matrix");
    Matrix m{key,int(t.shape[0]),int(t.shape[1]),{}};
    m.data.resize(size_t(m.n)*m.k);
    if (!in.seekg(length+8+t.begin).read(reinterpret_cast<char*>(m.data.data()),m.data.size()*2))
      throw std::runtime_error("short tensor: "+key);
    visit(m);
    ++count;
  }
  if (count!=counts[shard]) throw std::runtime_error("incomplete unscaled matrix set");
  return count;
}
}  // namespace trunk
