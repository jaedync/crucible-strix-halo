// Host C++20 unit test for QsaUnionStageKernel 8-wave balance (Qwen4 m_tiles=2 and Flash-Next m_tiles=3).
#include <array>
#include <cassert>
#include <cstdint>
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

void TestQsaUnionStage8RowAndBankFreeV() {
  static_assert(kQsaStageWaves == 8);
  static_assert(QsaStage8LoadersForMTiles(4) == 4);
  static_assert(QsaStageLoaderDims(4) == 64);
  static_assert(QsaStageLoaderVecs(4) == 8);

  // Exhaustively verify 8-bit row mask -> 4-bit M-tile mask collapse.
  for (int m = 0; m < 256; ++m) {
    const int tm = QsaUnion8TileMaskOf(static_cast<unsigned char>(m));
    int want = 0;
    for (int mt = 0; mt < 4; ++mt)
      if (m & (3 << (2 * mt))) want |= 1 << mt;
    assert(tm == want);
    assert((m == 0) == (tm == 0));
  }

  // Verify QsaUnionListInts(R) fits all 8-row tiles for every R in 1..2048 with zero extra VRAM.
  constexpr int kCap4 = 4 * 512 + 2 * 4;
  constexpr int kCap8 = 8 * 512 + 2 * 8;
  for (int R = 1; R <= 2048; ++R) {
    const size_t alloc = static_cast<size_t>((R + 3) / 4) * kCap4;
    const int tiles8 = (R + 7) / 8;
    for (int tile = 0; tile < tiles8; ++tile) {
      const int rows = (R - tile * 8) < 8 ? (R - tile * 8) : 8;
      const size_t max_entries = static_cast<size_t>(rows) * (512 + 2);
      const size_t base = static_cast<size_t>(tile) * kCap8;
      assert(base + max_entries <= alloc);
    }
  }

  // Verify 16-wave 8-row loader coverage AND 0% LDS bank conflicts for packed ds_store_b32
  // across ALL valid loader counts (2 = Flash-Next 4-row, 4 = Qwen4 4-row, 8 = Qwen4 8-row).
  for (const int loaders : {2, 4, 8}) {
    const int dims_per_loader = QsaStageLoaderDims(loaders);
    const int vecs = QsaStageLoaderVecs(loaders);
    const int half_vecs = vecs >> 1;
    assert(loaders * dims_per_loader == 256);

    // 1) Coverage of StageLoad<map=1> + StageStoreV<map=1> on vt[256][32] (exact 16-bit bit-equality).
    std::array<std::array<uint16_t, 32>, 256> ref_vt{};
    std::array<std::array<uint16_t, 32>, 256> packed_vt{};
    std::array<std::array<int, 32>, 256> write_hits{};
    for (int d = 0; d < 256; ++d)
      for (int k = 0; k < 32; ++k) ref_vt[d][k] = static_cast<uint16_t>((d << 5) | k);

    for (int slice = 0; slice < loaders; ++slice) {
      // Simulate StageLoad<1> into per-lane vr[vecs][4] (each uint32 holds 2 adjacent dims).
      std::array<std::array<std::array<uint32_t, 4>, 16>, 32> vr{};
      for (int lane = 0; lane < 32; ++lane) {
        for (int i = 0; i < vecs; ++i) {
          const int key = QsaStageKeyOf(1, lane, i, vecs);
          const int dim0 = slice * dims_per_loader + QsaStageChunkOf(1, lane, i, vecs) * 8;
          for (int w = 0; w < 4; ++w) {
            const uint32_t lo16 = ref_vt[dim0 + 2 * w][key];
            const uint32_t hi16 = ref_vt[dim0 + 2 * w + 1][key];
            vr[lane][i][w] = lo16 | (hi16 << 16);
          }
        }
      }
      // Simulate packed ds_store_b32 and check bank uniqueness across all 32 lanes per store.
      for (int j = 0; j < half_vecs; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
          // Select v per lane without dynamic indexing.
          std::array<std::array<uint32_t, 4>, 32> v{};
          for (int lane = 0; lane < 32; ++lane) {
            const int hi = lane >> 4;
            const int idx = (pass == 0) ? (hi ? j + half_vecs : j) : (hi ? j : j + half_vecs);
            v[lane] = vr[lane][idx];
          }
          for (int pair_q = 0; pair_q < 2; ++pair_q) {
            const int w_even = pair_q;
            const int w_odd = pair_q + 2;
            std::array<uint32_t, 32> send{};
            for (int lane = 0; lane < 32; ++lane) {
              const int odd = lane & 1;
              send[lane] = odd ? v[lane][w_even] : v[lane][w_odd];
            }
            for (int sub = 0; sub < 2; ++sub) {
              const int q = 2 * pair_q + sub;
              std::array<int, 32> bank_hits{};
              for (int lane = 0; lane < 32; ++lane) {
                const int lo = lane & 15, hi = lane >> 4, odd = lo & 1;
                const uint32_t mine = odd ? v[lane][w_odd] : v[lane][w_even];
                const uint32_t peer = send[lane ^ 1];
                const uint32_t lw = odd ? peer : mine;
                const uint32_t hw = odd ? mine : peer;
                const uint32_t packed = (sub == 0) ? ((lw & 0xffffu) | (hw << 16))
                                                   : ((lw >> 16) | (hw & 0xffff0000u));
                const int row = QsaStageVPackedRow(slice, dims_per_loader, j, hi, odd, q);
                const int col32 = QsaStageVPackedCol32(hi, lo, pass);
                const int bank = QsaStageVPackedBank(row, col32, 40);
                bank_hits[bank] += 1;
                packed_vt[row][2 * col32] = static_cast<uint16_t>(packed & 0xffffu);
                packed_vt[row][2 * col32 + 1] = static_cast<uint16_t>(packed >> 16);
                write_hits[row][2 * col32] += 1;
                write_hits[row][2 * col32 + 1] += 1;
              }
              // All 32 lanes must hit 32 distinct banks (0% bank conflicts).
              for (int b = 0; b < 32; ++b) assert(bank_hits[b] == 1);
            }
          }
        }
      }
    }
    for (int d = 0; d < 256; ++d) {
      for (int k = 0; k < 32; ++k) {
        assert(write_hits[d][k] == 1);
        assert(packed_vt[d][k] == ref_vt[d][k]);
      }
    }
  }
}

void TestSourceContracts() {
  const std::string uni = ReadText("engine/layers/kernels/prefill_qsa_union.h");
  const std::string sel = ReadText("engine/layers/kernels/prefill_qsa_select.h");
  assert(uni.find("QsaStageLoadersForMTiles(kUnionMTiles)") != std::string::npos);
  assert(uni.find("QsaStage8LoadersForMTiles(kUnion8MTiles)") != std::string::npos);
  assert(uni.find("active_qk") == std::string::npos);
  // Regression guard: dropped WMMA BF16 scorer must not be wired into select dispatch.
  assert(sel.find("prefill_qsa_score_wmma.h") == std::string::npos);
}
}  // namespace

int main() {
  TestQsaUnionStage8WaveBalance();
  TestQsaUnionStage8RowAndBankFreeV();
  TestSourceContracts();
  std::puts("qsa_union_stage_test: PASS");
  return 0;
}
