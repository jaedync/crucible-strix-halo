// Physical coordinates determine the floating-point accumulation order, even after row deduplication.
#include "../engine/gfx1151/channel_stagger.h"

#include <cassert>
#include <random>
#include <vector>

using namespace crucible;

static void Check(int n, int offset, int seed) {
  assert(offset == seed % n);
  const ChannelStagger at{n, offset};
  std::vector<bool> seen(n);
  for (int i = 0; i < n; ++i) {
    const int chunk = at(i);
    assert(chunk == (seed + i) % n);
    assert(!seen[chunk]);
    seen[chunk] = true;
  }
}

int main() {
  std::mt19937 rng(1151);
  for (int n = 1; n <= 257; ++n) {
    for (int wave = 0; wave < 8; ++wave) {
      const int task = rng() % 4096, group = rng() % 512, stream = rng() % 512;
      Check(n, DenseChannelOffset(n, wave, task), 5 * wave + 3 * task);
      for (int plane : {0, 1}) {
        Check(n, DenseChannelOffset(n, wave, group, plane), 5 * wave + 3 * group + 7 * plane);
        Check(n, (wave * kGroupedWaveStride + GroupedChannelPhase(group, plane, stream)) % n,
              3 * wave + 5 * group + 7 * plane + 3 * stream);
      }
    }
    Check(n, 0, 0);
  }
}
