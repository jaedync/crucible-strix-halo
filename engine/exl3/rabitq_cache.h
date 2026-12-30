// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "rabitq_policy.h"
#include "../runtime/sha256.h"
#include <fstream>
#include <span>
#include <vector>

namespace crucible::rabitq {
using CacheKey = std::array<uint8_t, 32>;
struct CacheHeader {
  char magic[8] = {'R','A','B','I','T','Q','0','1'};
  uint32_t width, rank;
  CacheKey weights{}, calibration{};
};
static_assert(sizeof(CacheHeader) == 80);

inline CacheKey CacheDigest(const CacheHeader& h, std::span<const double> basis) {
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(&h), sizeof(h));
  sha.Update(reinterpret_cast<const uint8_t*>(basis.data()), basis.size_bytes());
  return sha.Digest();
}

inline bool CheckCache(const CacheHeader& h, unsigned width, const CacheKey& weights,
                       std::span<const double> basis, const CacheKey& digest) {
  if (std::memcmp(h.magic, "RABITQ01", 8) || width != h.width || !width || width > kMaxDim ||
      (h.rank != 64 && h.rank != 128) || h.weights != weights || h.calibration == CacheKey{} ||
      basis.size() != width * h.rank || CacheDigest(h, basis) != digest) return false;
  for (unsigned i = 0; i < h.rank; ++i) {
    for (unsigned j = 0; j <= i; ++j) {
      double dot = 0;
      for (unsigned k = 0; k < width; ++k) dot += basis[i * width + k] * basis[j * width + k];
      if (!(std::abs(dot - double(i == j)) <= 1e-10)) return false;
    }
  }
  return true;
}

inline std::vector<double> ReadCache(const char* path, unsigned width, const CacheKey& weights) {
  std::ifstream file(path, std::ios::binary);
  CacheHeader h{};
  if (!file.read(reinterpret_cast<char*>(&h), sizeof(h)) || h.width != width || width > kMaxDim ||
      (h.rank != 64 && h.rank != 128)) throw std::runtime_error("invalid RaBitQ PCA header");
  std::vector<double> basis(width * h.rank);
  CacheKey digest{};
  if (!file.read(reinterpret_cast<char*>(basis.data()), basis.size() * sizeof(double)) ||
      !file.read(reinterpret_cast<char*>(digest.data()), digest.size()) || file.peek() != EOF || file.bad() ||
      !CheckCache(h, width, weights, basis, digest)) throw std::runtime_error("incompatible RaBitQ PCA cache");
  return basis;
}
}  // namespace crucible::rabitq
