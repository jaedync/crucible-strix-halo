// Host C++20 unit test for QsaUnionStageKernel 8-wave balance (Qwen4 m_tiles=2 and Flash-Next m_tiles=3).
#include <array>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "../engine/layers/kernels/qsa_union_lds.h"

#ifndef CRUCIBLE_REPO_ROOT
#define CRUCIBLE_REPO_ROOT "."
#endif

namespace {
using namespace crucible::prefill;

std::string ReadText(const std::string& rel) {
  std::ifstream in(std::string(CRUCIBLE_REPO_ROOT) + "/" + rel);
  assert(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void TestQsaUnionStage8WaveBalance() {
  static_assert(kQsaStageWaves == 8);
  // Qwen4 (kQsaGqa == 8, m_tiles == 2): 4 QK/Softmax waves + 4 Loader waves = 8/8 active.
  static_assert(QsaStageLoadersForMTiles(2) == 4);
  static_assert(QsaStageLoaderDims(4) == 64);
  static_assert(QsaStageLoaderVecs(4) == 8);
  // Flash-Next (kQsaGqa == 12, m_tiles == 3): 6 QK/Softmax waves + 2 Loader waves = 8/8 active (unchanged).
  static_assert(QsaStageLoadersForMTiles(3) == 2);
  static_assert(QsaStageLoaderDims(2) == 128);
  static_assert(QsaStageLoaderVecs(2) == 16);

  for (const int m_tiles : {2, 3}) {
    const int qk_waves = 2 * m_tiles;
    const int softmax_waves = (4 * (16 * m_tiles)) / 32;
    const int loaders = QsaStageLoadersForMTiles(m_tiles);
    const int dims_per_loader = QsaStageLoaderDims(loaders);
    const int vecs = QsaStageLoaderVecs(loaders);
    assert(qk_waves + loaders == kQsaStageWaves);
    assert(softmax_waves + loaders == kQsaStageWaves);
    assert(loaders * dims_per_loader == 256);

    for (const int map : {0, 1}) {
      for (const int g : {0, 1}) {
        // Every (key in 0..31, dim in 0..255) must be loaded and stored to kst/vt exactly once at exact byte offset.
        std::array<std::array<int, 256>, 32> hits{};
        for (int slice = 0; slice < loaders; ++slice) {
          for (int lane = 0; lane < 32; ++lane) {
            const int lo = lane & 15;
            const int hi = lane >> 4;
            for (int i = 0; i < vecs; ++i) {
              const int key = QsaStageKeyOf(map, lane, i, vecs);
              const int chunk = QsaStageChunkOf(map, lane, i, vecs);
              const int dim0 = slice * dims_per_loader + chunk * 8;
              const int byte_off = QsaStageLoadByteOffset(map, g, slice, loaders, hi, i, vecs);
              const int want_byte_off = g * 512 + dim0 * 2;
              assert(key >= 0 && key < 32);
              assert(dim0 >= 0 && dim0 + 8 <= 256);
              assert(byte_off == want_byte_off);
              // Map 1 coalescing invariant: i < vecs/2 reads keys 0..15 (pa), i >= vecs/2 reads keys 16..31 (pb).
              if (map == 1) assert(key == (i < vecs / 2 ? lo : 16 + lo));
              // Flash-Next (m_tiles == 3, loaders == 2, vecs == 16) must match legacy formula identically.
              if (m_tiles == 3) {
                const int old_key = map == 0 ? lane : lo + 16 * (i >> 3);
                const int old_chunk = map == 0 ? i : 2 * (i & 7) + hi;
                const int old_off = g * 512 + slice * 256 + (map == 1 ? hi * 16 : 0) +
                                    (map == 0 ? i * 16 : (i & 7) * 32);
                assert(key == old_key && chunk == old_chunk && byte_off == old_off);
              }
              for (int k = 0; k < 8; ++k) hits[key][dim0 + k] += 1;
            }
          }
        }
        for (int key = 0; key < 32; ++key)
          for (int d = 0; d < 256; ++d) assert(hits[key][d] == 1);
      }
    }
  }
}

void TestSourceContracts() {
  const std::string uni = ReadText("engine/layers/kernels/prefill_qsa_union.h");
  const std::string sel = ReadText("engine/layers/kernels/prefill_qsa_select.h");
  assert(uni.find("QsaStageLoadersForMTiles(kUnionMTiles)") != std::string::npos);
  assert(uni.find("active_qk") == std::string::npos);
  // Regression guard: dropped WMMA BF16 scorer must not be wired into select dispatch.
  assert(sel.find("prefill_qsa_score_wmma.h") == std::string::npos);
}
}  // namespace

int main() {
  TestQsaUnionStage8WaveBalance();
  TestSourceContracts();
  std::puts("qsa_union_stage_test: PASS");
  return 0;
}
