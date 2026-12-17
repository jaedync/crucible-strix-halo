// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../engine/model/nemochonk/kernels/huffman.h"
#include <charconv>
#include <fstream>

namespace crucible::nemochonk::kernels::huffman {
inline std::vector<uint16_t> ReadMatrix(const char* path, std::string_view offset, std::string_view rows) {
  const auto parse = [](std::string_view s) {
    uint64_t n = 0;
    const auto result = std::from_chars(s.data(), s.data() + s.size(), n);
    if (result.ec != std::errc{} || result.ptr != s.data() + s.size()) {
      throw std::invalid_argument("expected a decimal byte offset and row count");
    }
    return n;
  };
  const uint64_t start = parse(offset), count = parse(rows);
  if (!count || count > kMaxRows) throw std::invalid_argument("rows must be in 1..262144");
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const std::streamoff size = file.tellg();
  if (size < 0) throw std::runtime_error("cannot open or size matrix file");
  const auto bytes = count * kCols * 2;
  if (start > uint64_t(size) || bytes > uint64_t(size) - start) {
    throw std::invalid_argument("requested BF16 rows exceed file size");
  }
  std::vector<uint16_t> weights(count * kCols);
  if (!file.seekg(start).read(reinterpret_cast<char*>(weights.data()), bytes)) {
    throw std::runtime_error("cannot read BF16 matrix");
  }
  return weights;
}

}  // namespace crucible::nemochonk::kernels::huffman
