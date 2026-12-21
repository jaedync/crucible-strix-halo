// SPDX-License-Identifier: Apache-2.0
// Wrap verified beam-64 full-k54 raw encoder output into trunk.safetensors and its index.
#include "../engine/model/nemochonk/trunk_pack.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unordered_set>

int main(int argc, char** argv) try {
  using namespace crucible;
  using namespace crucible::nemochonk;
  using namespace crucible::nemochonk::trunk;
  namespace fs = std::filesystem;
  Require(argc == 3, "usage: nemochonk_trunk_pack RAW_ROOT OUT");
  const fs::path raw_root = argv[1];
  const fs::path dir = argv[2];
  Require(!fs::exists(dir / kIndex) && !fs::exists(dir / kFile), "sidecar output already exists");

  const Pack pack;
  auto raw_dir = [&](int code) { return raw_root / ("raw" + std::to_string(code)); };

  // Validate all arm markers and raw tensor files before creating or writing any output artifact.
  std::unordered_set<int> verified;
  for (const auto& t : pack.tensors) {
    if (verified.insert(t.code).second) {
      const std::string marker = ReadText(raw_dir(t.code) / "complete");
      const std::string base = std::string(kCalibration) + ":" + std::to_string(t.code) + ":64";
      const bool ok = marker == (base + ":full-k54:0.3") ||
                      (t.code == 4 && marker == (base + ":gdp-k:0.3")) ||
                      (t.code == 5 && marker == (base + ":non-gdp:0.3"));
      Require(ok, "missing verified beam-64 full-k54 raw arm marker");
    }
    if (t.dtype != "I32") {
      const fs::path src = raw_dir(t.code) / t.key;
      Require(fs::is_regular_file(src) && fs::file_size(src) == t.bytes, "wrong encoded tensor size");
    }
  }

  fs::create_directories(dir);
  const fs::path tmp_file = dir / (std::string(kFile) + ".tmp");
  const fs::path tmp_index = dir / (std::string(kIndex) + ".tmp");
  std::ofstream out(tmp_file, std::ios::binary | std::ios::trunc);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  uint64_t header_bytes = pack.header.size();
  out.write(reinterpret_cast<const char*>(&header_bytes), sizeof(header_bytes));
  out.write(pack.header.data(), header_bytes);
  std::vector<char> tmp(8 << 20);
  for (const auto& t : pack.tensors) {
    if (t.dtype == "I32") {
      out.write(reinterpret_cast<const char*>(&kMul1), 4);
      continue;
    }
    File file(raw_dir(t.code) / t.key);
    Require(file.size == t.bytes, "wrong encoded tensor size");
    for (uint64_t offset = 0; offset < t.bytes; offset += tmp.size()) {
      size_t n = std::min<uint64_t>(tmp.size(), t.bytes - offset);
      file.Read(offset, tmp.data(), n);
      out.write(tmp.data(), n);
    }
  }
  out.flush();
  out.close();

  const std::string hash = ShardDigest(tmp_file.string());
  const std::string index_text = pack.IndexJson(hash);
  pack.ValidateFile(File(tmp_file.string()));
  Require(pack.ValidateIndex(index_text) == hash, "packed index validation failed");

  std::ofstream index(tmp_index, std::ios::trunc);
  index.exceptions(std::ios::badbit | std::ios::failbit);
  index << index_text;
  index.flush();
  index.close();

  fs::rename(tmp_file, dir / kFile);
  fs::rename(tmp_index, dir / kIndex);
  st::Checkpoint check(dir, kIndex);
  for (const auto& t : pack.tensors) check.Require(t.key, {t.dtype}, t.shape);
  std::cout << "full-k54 bytes=" << pack.payload << " sha256=" << hash << '\n';
} catch (const std::exception& e) {
  std::cerr << "pack: " << e.what() << '\n';
  return 1;
}
