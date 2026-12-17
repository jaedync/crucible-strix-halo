// SPDX-License-Identifier: Apache-2.0
// Host oracle for the native MXFP8 weight pairs. Do not use the device codec here.
#pragma once

#include "../../engine/exl3/safetensors.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mx8_data {
static_assert(std::endian::native == std::endian::little);

struct Matrix {
  std::string name;
  int n, k;
  std::vector<uint16_t> weight;
  std::vector<float> scale;
};

inline float Expand(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }

// The checkpoint uses positive, normal powers of two, not all E8M0 values.
inline uint8_t ScaleExponent(float scale) {
  const auto bits = std::bit_cast<uint32_t>(scale);
  const auto exponent = bits >> 23;
  if (exponent < 1 || exponent > 254 || (bits & 0x7fffff))
    throw std::invalid_argument("invalid MXFP8 qscale_weight");
  return uint8_t(exponent);
}

namespace detail {
inline constexpr auto kCodebook = [] {
  std::array<float, 256> values{};
  for (uint32_t i = 0; i < 128; ++i) {
    // Normal values differ from binary32 by the bias and the mantissa width.
    if (i == 127) values[i] = std::numeric_limits<float>::quiet_NaN();
    else if (i < 8) values[i] = i * 0x1p-9f;
    else values[i] = std::bit_cast<float>((i + 8 * (127 - 7)) << 20);
    values[i + 128] = -values[i];
  }
  return values;
}();
}  // namespace detail

inline constexpr float Decode(uint8_t code) { return detail::kCodebook[code]; }

// Pass the original weight divided by its block scale. Every midpoint is
// exactly BF16. One sticky bit distinguishes an exact tie from a larger float.
inline uint8_t Encode(float unscaled) {
  static constexpr auto nearest = [] {
    std::array<uint8_t, 65536> codes{};
    auto first = codes.begin();
    for (int i = 0; i <= 126; ++i) {
      const float boundary = i == 126 ? std::numeric_limits<float>::infinity() : (Decode(i) + Decode(i + 1)) / 2;
      // The lower code includes the boundary only when even. This also
      // clamps infinity to 448. The remaining bit patterns are NaNs.
      const auto key = (std::bit_cast<uint32_t>(boundary) >> 16) * 2;
      auto last = codes.begin() + key + !(i & 1);
      std::fill(first, last, uint8_t(i));
      first = last;
    }
    std::fill(first, codes.end(), uint8_t(127));
    return codes;
  }();
  const uint32_t bits = std::bit_cast<uint32_t>(unscaled);
  const unsigned key = ((bits >> 16) & 0x7fff) * 2 + ((bits & 0xffff) != 0);
  return ((bits >> 24) & 128) | nearest[key];
}

struct Errors {
  uint64_t count = 0, changed = 0;
  double max_abs = 0, squared_error = 0, squared_reference = 0;

  // Compare the BF16 result of Decode(code) * scale with the source bits.
  void Add(uint16_t original, float decoded) {
    const uint32_t bits = std::bit_cast<uint32_t>(decoded);
    const uint16_t rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
    if (!std::isfinite(decoded) || !std::isfinite(Expand(original)) || !std::isfinite(Expand(rounded)))
      throw std::invalid_argument("non-finite MXFP8 round trip");
    const double x = Expand(original);
    const double delta = Expand(rounded) - x;
    ++count;
    changed += original != rounded;
    max_abs = std::max(max_abs, std::abs(delta));
    squared_error += delta * delta;
    squared_reference += x * x;
  }
  double Rms() const { return count ? std::sqrt(squared_error / count) : 0; }
  double RelativeRms() const {
    if (squared_reference) return std::sqrt(squared_error / squared_reference);
    return squared_error ? std::numeric_limits<double>::infinity() : 0;
  }
};

namespace detail {
struct Pair {
  std::string name;
  int n, k;
  uint64_t weight, scale;  // Offsets from the start of the payload.
};

// The pinned shard lists fields in this order and tensors in payload order.
// Check every span, including the tensors that do not belong to the trunk.
inline auto Tensors(std::string_view header, uint64_t payload) {
  st::Scanner s(header, "NemoChonk shard", /*recover=*/true);
  auto field = [&](std::string_view key) {
    if (s.Str() != key) throw std::runtime_error("unexpected safetensors field");
    s.Expect(':');
  };
  std::map<std::string, st::TensorInfo> tensors;
  uint64_t cursor = 0;
  s.Expect('{');
  while (!s.Peek('}')) {
    const auto name = s.Str();
    s.Expect(':');
    s.Expect('{');
    st::TensorInfo t;
    field("dtype");
    t.dtype = s.Str();
    s.Expect(',');
    field("shape");
    t.shape = s.IntArray();
    s.Expect(',');
    field("data_offsets");
    const auto offsets = s.IntArray();
    s.Expect('}');
    s.Separator('}');

    uint64_t bytes = st::DtypeBytes(t.dtype);
    if (!bytes) throw std::runtime_error("unknown safetensors dtype");
    for (int64_t dim : t.shape) {
      if (dim <= 0 || uint64_t(dim) > (payload - cursor) / bytes) throw std::runtime_error("invalid tensor shape");
      bytes *= dim;
    }
    if (offsets.size() != 2 || offsets[0] < 0 || offsets[1] < 0 || bytes > payload - cursor ||
        uint64_t(offsets[0]) != cursor || uint64_t(offsets[1]) != cursor + bytes)
      throw std::runtime_error("invalid safetensors data_offsets");
    t.begin = cursor;
    cursor += bytes;
    if (!tensors.emplace(name, std::move(t)).second) throw std::runtime_error("duplicate tensor");
  }
  s.Expect('}');
  s.Finish();
  if (cursor != payload) throw std::runtime_error("unexpected safetensors payload size");

  return tensors;
}

inline std::vector<Pair> Pairs(std::string_view header, uint64_t payload) {
  const auto tensors=Tensors(header,payload);
  std::vector<Pair> pairs;
  constexpr std::string_view suffix = ".qscale_weight";
  for (const auto& [name, scale] : tensors) {
    if (!name.starts_with("layers.") || !name.ends_with(suffix)) continue;
    auto key = name.substr(0, name.size() - suffix.size()) + ".weight";
    const auto it = tensors.find(key);
    if (it == tensors.end()) throw std::runtime_error("missing MXFP8 weight");
    const auto& w = it->second;
    if (w.dtype != "BF16" || scale.dtype != "F32" || w.shape.size() != 2 || scale.shape.size() != 2 ||
        w.shape[0] > (4 * 3072) || w.shape[1] > (4 * 3072) || w.shape[1] % 32 ||
        scale.shape[0] != w.shape[0] || scale.shape[1] != w.shape[1] / 32)
      throw std::runtime_error("invalid MXFP8 weight and scale pair");
    pairs.push_back({key, int(w.shape[0]), int(w.shape[1]), w.begin, scale.begin});
  }
  return pairs;
}
}  // namespace detail

// Read one matrix at a time. The callback can borrow it only until it returns.
template<class F> void Each(const std::string& shard_path, F f) {
  std::ifstream in(shard_path, std::ios::binary | std::ios::ate);
  const std::streamoff size = in.tellg();
  uint64_t length = 0;
  if (size < 8 || !in.seekg(0).read(reinterpret_cast<char*>(&length), sizeof(length)) ||
      length != 2132120 || length > uint64_t(size - 8))
    throw std::runtime_error("expected NemoChonk shard 1");
  std::string json(length, '\0');
  if (!in.read(json.data(), length)) throw std::runtime_error("short safetensors header");
  // FNV-1a detects layout changes from snapshot 9cd610c3. It does not verify the payload.
  uint64_t hash = 14695981039346656037ull;
  for (unsigned char c : json) hash = (hash ^ c) * 1099511628211ull;
  if (hash != 0xee1ba19cd5d90812ull) throw std::runtime_error("unexpected NemoChonk shard 1 header");
  const auto base = 8 + length;
  const auto pairs = detail::Pairs(json, size - base);
  if (pairs.size() != 104) throw std::runtime_error("incomplete MXFP8 trunk");
  auto read = [&](uint64_t offset, auto& values) {
    if (!in.seekg(base + offset).read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(values[0])))
      throw std::runtime_error("short MXFP8 tensor read");
  };
  for (const auto& p : pairs) {
    Matrix m{p.name, p.n, p.k, {}, {}};
    const size_t count = size_t(m.n) * m.k;
    m.scale.resize(count / 32);
    read(p.scale, m.scale);
    for (float scale : m.scale) ScaleExponent(scale);
    m.weight.resize(count);
    read(p.weight, m.weight);
    f(std::as_const(m));
  }
}
}  // namespace mx8_data
