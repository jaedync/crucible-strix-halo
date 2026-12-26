#include "../../engine/model/hy4flash/weights.h"

#include <cassert>
#include <iostream>

namespace hy = crucible::hy4flash;

// Compare to a metadata stream without opening any model payload. One line per tensor:
// name dtype byte_count dim0 ... dimN. For a scalar the line ends after byte_count.
static void CheckManifest(const std::string& path, bool backbone, bool official, bool honkware) {
  std::ifstream file(path);
  assert(file);
  std::unordered_map<std::string, st::TensorInfo> entries;
  for (std::string line; std::getline(file, line);) {
    std::istringstream in(line);
    std::string key;
    st::TensorInfo ti;
    in >> key >> ti.dtype >> ti.end;
    assert(in);
    for (int64_t dim; in >> dim;) ti.shape.push_back(dim);
    const auto inserted = entries.emplace(key, ti);
    assert(inserted.second);
  }
  uint64_t total = 0;
  hy::WeightSchema schema([&](const hy::TensorSpec& spec) {
    const auto found = entries.find(spec.name);
    hy::Require(found != entries.end(), spec.name);
    hy::CheckTensor(spec, found->second);
    total += found->second.end;
    entries.erase(found);
  }, official);
  if (backbone) schema.Backbone(honkware);
  else schema.Draft();
  assert(entries.empty());
  std::cout << path << ": " << total << " payload bytes\n";
}

static void CheckSchema(bool backbone, bool official, size_t expected) {
  size_t count = 0;
  hy::WeightSchema schema([&](const hy::TensorSpec& spec) {
    st::TensorInfo ti;
    ti.shape = spec.shape;
    ti.dtype = spec.dtype;
    hy::CheckTensor(spec, ti);
    if (spec.name.ends_with(".trellis")) {
      assert(ti.shape.back() >= 48);
      ti.shape.back() = ti.shape.back() == 64 ? 80 : 64;
    } else ti.dtype = "U8";
    bool rejected = false;
    try {
      hy::CheckTensor(spec, ti);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    assert(rejected);
    ++count;
  }, official);
  if (backbone) schema.Backbone(false);
  else schema.Draft();
  assert(count == expected);
}

int main(int argc, char** argv) {
  if (argc == 1) {
    CheckSchema(true, false, 255354);
    CheckSchema(false, false, 223);
    CheckSchema(false, true, 91);
    return 0;
  }
  assert(argc == 8);
  for (int i = 1; i <= 3; ++i) assert(hy::ParseConfig(hy::ReadConfig(argv[i])).exl3 == (i > 1));
  for (int i = 4; i <= 7; ++i) CheckManifest(argv[i], i <= 5, i == 7, i == 5);
}
