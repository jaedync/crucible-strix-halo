// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../engine/model/nemochonk/kernels/huffman.h"
#include <random>

namespace huffman_fixture {
namespace h = crucible::nemochonk::kernels::huffman;
struct Shape { int n, k, copies; };
// The draft adds one copy of each MoE and DSA projection.
inline constexpr Shape shapes[] = {
    {3072,1536,32}, {768,3072,29}, {3072,768,29}, {512,3072,29},
    {128,3072,9}, {4,3072,9}, {24,3072,32}, {72,3072,32}};
inline constexpr int batches[] = {1,2,3,4,5,6,7,8,9,16,17,64};

inline std::vector<uint16_t> Weights(int n, int k, bool mixed) {
  std::mt19937 rng(0x1151+n+k);
  std::vector<uint16_t> weights(n*k);
  constexpr uint16_t high[] = {0x3c,0xbc,0x3c,0xbc,0x3b,0xbb,0x3d,0xbd};
  for (auto& w : weights) w = (high[rng()%8]<<8) | (rng()&255);
  if (mixed) {
    // A native group between compressed groups, with finite products.
    for (unsigned j=h::kCols;j<2*h::kCols;++j) weights[j] = 1+rng()%0x5000;
    weights.front() = 1;
    weights.back() = 0x8001;
  }
  return weights;
}

inline std::vector<float> Inputs(int rows, int k) {
  std::mt19937 rng(0x3072+k);
  std::vector<float> x(rows*k);
  for (auto& v : x) v = (int(rng()>>8)-0x800000)*0x1p-23f;
  return x;
}
}  // namespace huffman_fixture
