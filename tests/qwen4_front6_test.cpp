#define QWEN4_MODEL_TARGET 1
#include "../engine/exl3/front6.h"
#include "../engine/model/flashnext/geometry.h"
#include <cassert>
#include <cstddef>

using namespace crucible;

int main() {
  struct Job { int I, O, S, K; };
  const Job output{kMixerOutWidth, kHidden, DecodeSplits({{kMixerOutWidth, kHidden}}).front(), 6};
  assert(output.S == 8);
  for (int r = 0; r <= 32; ++r) {
    assert(Front6Fits(output, r) == (r >= 1 && r <= 4));
  }
  for (Job bad : {Job{4096, 2048, 4, 6}, Job{4096, 2048, 8, 5}, Job{4096, 2048, 0, 6},
                  Job{3072, 2048, 8, 6}, Job{4096, 129, 8, 6}}) assert(!Front6Fits(bad, 1));
  // Every front-order split must visit exactly the same tiles as the generic ring.
  for (int span : {16, 32, 64, 128}) {
    for (int splits : {8}) {
      for (int b : {8, 40, 128, 512}) {
        const int a = span * splits;
        std::vector<unsigned char> hits(a * b);
        for (int col = 0; col < b; ++col)
          for (int s = 0; s < splits; ++s) {
            const Front6Cursor cursor(col, s, b, splits);
            for (int i = 0; i < span; ++i) {
              const size_t actual = cursor.Tile(i / 4) + i % 4;
              const int group = s * (b / kFrontCols) + col / kFrontCols;
              const int chunk = i / kFrontTiles * splits * (b / kFrontCols) + group;
              const size_t tile = (chunk * kFrontCols + col % kFrontCols) * kFrontTiles + i % kFrontTiles;
              assert(actual == tile);
              assert(hits.at(actual)++ == 0);
            }
          }
        for (auto n : hits) assert(n == 1);
      }
    }
  }
}
